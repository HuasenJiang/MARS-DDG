import os
import csv
import time
import json
import torch
import random
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import torch.nn.functional as F

MARS_DDG_ROOT = Path(__file__).resolve().parent
if str(MARS_DDG_ROOT) not in sys.path:
    sys.path.insert(0, str(MARS_DDG_ROOT))
os.chdir(MARS_DDG_ROOT)
DATA_DIR = MARS_DDG_ROOT / "mars_ddg" / "data"
DEFAULT_OUTPUT_DIR = MARS_DDG_ROOT / "results"

from mars_ddg.models.mars_ddg import MARSDDG, MixedSemanticCodebook, SequenceDiscriminator, AngularDiscriminator, SpatialDiscriminator
from mars_ddg.models import microenvironment as microenvironment_lib
from trainer import CrossValidation, recursive_to
from dataset import SkempiDatasetManager, get_SARS_data,get_pretrain_data
from utils import set_seed, check_dir, eval_skempi_three_modes, eval_skempi, save_code, load_config

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def train_discriminator_1D(discriminator, optimizer, gene_1D, true_1D):
    """
    训练1D判别器：处理序列级特征
    """
    discriminator.train()

    # 真实样本
    real_output = discriminator(true_1D.detach())
    real_loss = F.binary_cross_entropy(real_output, torch.ones_like(real_output))

    # 生成样本
    fake_output = discriminator(gene_1D.detach())
    fake_loss = F.binary_cross_entropy(fake_output, torch.zeros_like(fake_output))

    # 总损失
    d_loss = real_loss + fake_loss

    # 更新判别器
    optimizer.zero_grad()
    d_loss.backward()
    optimizer.step()

    return d_loss.item()


def train_discriminator_2D(discriminator, optimizer, gene_2D, true_2D):
    """
    训练2D判别器：处理残基对特征
    """
    discriminator.train()

    # 处理2D特征（如图注意力机制）
    real_output = discriminator(true_2D.detach())
    real_loss = F.binary_cross_entropy(real_output, torch.ones_like(real_output))

    fake_output = discriminator(gene_2D.detach())
    fake_loss = F.binary_cross_entropy(fake_output, torch.zeros_like(fake_output))

    d_loss = real_loss + fake_loss

    optimizer.zero_grad()
    d_loss.backward()
    optimizer.step()

    return d_loss.item()


def train_discriminator_3D(discriminator, optimizer, gene_3D, true_3D):
    """
    训练3D判别器：处理结构级特征
    """
    discriminator.train()

    # 处理3D结构特征
    real_output = discriminator(true_3D.detach())
    real_loss = F.binary_cross_entropy(real_output, torch.ones_like(real_output))

    fake_output = discriminator(gene_3D.detach())
    fake_loss = F.binary_cross_entropy(fake_output, torch.zeros_like(fake_output))

    d_loss = real_loss + fake_loss

    optimizer.zero_grad()
    d_loss.backward()
    optimizer.step()

    return d_loss.item()


def train_generator_adversarial(generator, d_1D, d_2D, d_3D, gene_feat, true_feat):
    """
    通过三个判别器的对抗损失训练生成器
    """
    generator.train()

    # 计算各判别器对生成特征的评价
    adv_loss_1D = F.binary_cross_entropy(
        d_1D(gene_feat[0]),
        torch.ones_like(d_1D(true_feat[0]))
    )

    adv_loss_2D = F.binary_cross_entropy(
        d_2D(gene_feat[1]),
        torch.ones_like(d_2D(true_feat[1]))
    )

    adv_loss_3D = F.binary_cross_entropy(
        d_3D(gene_feat[2]),
        torch.ones_like(d_3D(true_feat[2]))
    )

    # # 组合对抗损失（可加权）
    # total_adv_loss = (args.loss_weight_1D * adv_loss_1D +
    #                   args.loss_weight_2D * adv_loss_2D +
    #                   args.loss_weight_3D * adv_loss_3D)

    # total_adv_loss = adv_loss_1D + adv_loss_2D + adv_loss_3D
    total_adv_loss = adv_loss_1D + adv_loss_2D + adv_loss_3D

    return total_adv_loss


def pretrain(epoch, vae_model, vae_optimizer, discriminator_1D, discriminator_1D_optimizer, discriminator_2D,
             discriminator_2D_optimizer, discriminator_3D, discriminator_3D_optimizer):
    vae_model.train()

    batch = recursive_to(next(dataloader.pretrain_loader), device)
    # batch = recursive_to(next(pretrainloader), device)
    _, gene_feat, true_feat, e_q_loss, s_recon_loss, h_recon_loss, x_recon_loss = vae_model(batch)
    loss_vae = e_q_loss * args.loss_weight + s_recon_loss + h_recon_loss + x_recon_loss

    # 训练判别器
    d_loss_1D = train_discriminator_1D(discriminator_1D, discriminator_1D_optimizer,
                                       gene_feat[0], true_feat[0])
    d_loss_2D = train_discriminator_2D(discriminator_2D, discriminator_2D_optimizer,
                                       gene_feat[1], true_feat[1])
    d_loss_3D = train_discriminator_3D(discriminator_3D, discriminator_3D_optimizer,
                                       gene_feat[2], true_feat[2])
    # 训练生成器（VAE）通过对抗损失
    g_adv_loss = train_generator_adversarial(vae_model, discriminator_1D, discriminator_2D, discriminator_3D,
                                             gene_feat, true_feat)

    # 组合总损失：重建损失 + 对抗损失
    total_loss = loss_vae + g_adv_loss

    vae_optimizer.zero_grad()
    total_loss.backward()
    vae_optimizer.step()

    if epoch % 100 == 1:
        # 计算判别器平均损失
        avg_d_loss = (d_loss_1D + d_loss_2D + d_loss_3D) / 3

        # 计算各损失占比
        total_all_loss = loss_vae.item() + g_adv_loss.item() + avg_d_loss
        vae_ratio = loss_vae.item() / total_all_loss * 100
        adv_ratio = g_adv_loss.item() / total_all_loss * 100
        d_ratio = avg_d_loss / total_all_loss * 100

        # 丰富的终端输出格式
        print("\033[1;36m" + "=" * 120 + "\033[0m")
        print("\033[1;33m{} | [VAE-GAN Pretrain] Epoch {}\033[0m".format(time.strftime("%Y-%m-%d %H-%M-%S"), epoch))
        print("\033[1;36m" + "-" * 120 + "\033[0m")

        # 总体损失信息
        print("\033[1;32mTotal Loss: {:.5f} (VAE: {:.1f}% | Adv: {:.1f}% | Disc: {:.1f}%)\033[0m".format(
            total_loss.item(), vae_ratio, adv_ratio, d_ratio))

        # VAE重建损失详情
        print(
            "\033[0;34mVAE Reconstruction: {:.5f} = {:.5f} (quant) + {:.5f} (seq) + {:.5f} (angle) + {:.5f} (coord)\033[0m".format(
                loss_vae.item(), e_q_loss * args.loss_weight,
                s_recon_loss.item(), h_recon_loss.item(), x_recon_loss.item()))

        # 对抗训练详情
        print(
            "\033[0;35mAdversarial Training: {:.5f} (Gen) | Discriminator: {:.5f} (1D) + {:.5f} (2D) + {:.5f} (3D) = {:.5f} (Avg)\033[0m".format(
                g_adv_loss.item(), d_loss_1D, d_loss_2D, d_loss_3D, avg_d_loss))

        # 损失组件详情
        print("\033[0;36mComponents: Quant: {:.5f} | Seq: {:.5f} | Angle: {:.5f} | Coord: {:.5f}\033[0m".format(
            e_q_loss.item(), s_recon_loss.item(), h_recon_loss.item(), x_recon_loss.item()))

        print("\033[1;36m" + "=" * 120 + "\033[0m")

        # 详细的文件日志记录
        log_file.write("{} | [GAN Pretrain] Epoch {}\n".format(time.strftime("%Y-%m-%d %H-%M-%S"), epoch))
        log_file.write("-" * 120 + "\n")
        log_file.write("Total Loss: {:.5f} | VAE Ratio: {:.1f}% | Adv Ratio: {:.1f}% | Disc Ratio: {:.1f}%\n".format(
            total_loss.item(), vae_ratio, adv_ratio, d_ratio))
        log_file.write(
            "VAE Reconstruction: {:.5f} = {:.5f} (quant) + {:.5f} (seq) + {:.5f} (angle) + {:.5f} (coord)\n".format(
                loss_vae.item(), e_q_loss.item() * args.loss_weight,
                s_recon_loss.item(), h_recon_loss.item(), x_recon_loss.item()))
        log_file.write(
            "Adversarial: Generator: {:.5f} | Discriminators: 1D: {:.5f}, 2D: {:.5f}, 3D: {:.5f}, Avg: {:.5f}\n".format(
                g_adv_loss.item(), d_loss_1D, d_loss_2D, d_loss_3D, avg_d_loss))
        log_file.write("Loss Components: Quant: {:.5f}, Seq: {:.5f}, Angle: {:.5f}, Coord: {:.5f}\n".format(
            e_q_loss.item(), s_recon_loss.item(), h_recon_loss.item(), x_recon_loss.item()))


def train(epoch):
    for fold in range(args.num_cvfolds):
        model, optimizer, _ = cv_mgr.get(fold)

        model.train()

        batch = recursive_to(next(dataloader.get_train_loader(fold)), device)
        if args.pre_epoch != 0:
            loss, _ = model(batch, vae_model)
        else:
            loss, _ = model(batch)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        optimizer.step()
        optimizer.zero_grad()

        if epoch % 100 == 1:
            print("\033[0;30;46m{} | [train] Epoch {} Fold {} | Loss {:.8f}\033[0m".format(
                time.strftime("%Y-%m-%d %H-%M-%S"), epoch, fold, loss.item()))
            log_file.write(
                "{} | [train] Epoch {} Fold {} | Loss {:.8f}\n".format(time.strftime("%Y-%m-%d %H-%M-%S"), epoch, fold,
                                                                       loss.item()))
            log_file.flush()


def validate(save=False):
    results = []
    val_loss_list = []

    with torch.no_grad():
        for fold in range(args.num_cvfolds):
            model, _, _ = cv_mgr.get(fold)

            model.eval()

            for i, batch in enumerate(tqdm(dataloader.get_val_loader(fold), desc='validate', dynamic_ncols=True)):
                batch = recursive_to(batch, device)
                if args.pre_epoch != 0:
                    loss, output_dict = model(batch, vae_model)
                else:
                    loss, output_dict = model(batch)
                val_loss_list.append(loss.item())

                for complex, num_muts, ddg_true, ddg_pred in zip(batch['complex'], batch['num_muts'],
                                                                 output_dict['ddG_true'], output_dict['ddG_pred']):
                    results.append({
                        'complex': complex,
                        'num_muts': num_muts,
                        'ddG': ddg_true.item(),
                        'ddG_pred': ddg_pred.item()
                    })

    results = pd.DataFrame(results)
    results['method'] = 'RDE'
    results['dataset'] = args.dataset
    if save is True:
        results.to_csv(os.path.join(save_dir, 'results.csv'), index=False)

    # ========== 核心修正：按数据集调用对应指标函数 ==========
    if args.dataset == 'S1131':
        # S1131仅计算single模式
        df_metrics = eval_skempi(results, mode='single').to_numpy().reshape(1, -1)  # 转为(1, 列数)，统一维度
    elif args.dataset == 'M1707':
        # M1707仅计算multiple模式
        df_metrics = eval_skempi(results, mode='multiple').to_numpy().reshape(1, -1)
    elif args.dataset == 'SKEMPI_v2':
        # SKEMPI_v2计算三种模式
        df_metrics = eval_skempi_three_modes(results).to_numpy()
    else:
        raise ValueError(f"不支持的数据集类型：{args.dataset}，仅支持S1131/M1707/SKEMPI_v2")

    # 创建颜色代码字典提高可读性
    COLORS = {
        'all': '\033[0;30;43m',  # 黄底黑字
        'single': '\033[0;30;42m',  # 绿底黑字
        'multiple': '\033[0;30;45m'  # 紫底黑字
    }

    # ========== 按数据集分支输出 ==========
    if args.dataset == 'S1131':
        mode = 'single'
        print(f"{COLORS[mode]}{time.strftime('%Y-%m-%d %H-%M-%S')} | [val_{mode[:3]}] "
              f"A-Pea {df_metrics[0][1]:.6f} A-Spe {df_metrics[0][2]:.6f} | "
              f"RMSE {df_metrics[0][3]:.6f} MAE {df_metrics[0][4]:.6f} AUROC {df_metrics[0][5]:.6f} | "
              f"P-Pea {df_metrics[0][6]:.6f} P-Spe {df_metrics[0][7]:.6f}\033[0m")
        log_file.write(f"{time.strftime('%Y-%m-%d %H-%M-%S')} | [val_{mode[:3]}] "
                       f"A-Pea {df_metrics[0][1]:.6f} A-Spe {df_metrics[0][2]:.6f} | "
                       f"RMSE {df_metrics[0][3]:.6f} MAE {df_metrics[0][4]:.6f} AUROC {df_metrics[0][5]:.6f} | "
                       f"P-Pea {df_metrics[0][6]:.6f} P-Spe {df_metrics[0][7]:.6f}\n")
    elif args.dataset == 'M1707':
        mode = 'multiple'
        print(f"{COLORS[mode]}{time.strftime('%Y-%m-%d %H-%M-%S')} | [val_{mode[:3]}] "
              f"A-Pea {df_metrics[0][1]:.6f} A-Spe {df_metrics[0][2]:.6f} | "
              f"RMSE {df_metrics[0][3]:.6f} MAE {df_metrics[0][4]:.6f} AUROC {df_metrics[0][5]:.6f} | "
              f"P-Pea {df_metrics[0][6]:.6f} P-Spe {df_metrics[0][7]:.6f}\033[0m")
        log_file.write(f"{time.strftime('%Y-%m-%d %H-%M-%S')} | [val_{mode[:3]}] "
                       f"A-Pea {df_metrics[0][1]:.6f} A-Spe {df_metrics[0][2]:.6f} | "
                       f"RMSE {df_metrics[0][3]:.6f} MAE {df_metrics[0][4]:.6f} AUROC {df_metrics[0][5]:.6f} | "
                       f"P-Pea {df_metrics[0][6]:.6f} P-Spe {df_metrics[0][7]:.6f}\n")
    elif args.dataset == 'SKEMPI_v2':
        for i, mode in enumerate(['all', 'single', 'multiple']):
            print(f"{COLORS[mode]}{time.strftime('%Y-%m-%d %H-%M-%S')} | [val_{mode[:3]}] "
                  f"A-Pea {df_metrics[i][1]:.6f} A-Spe {df_metrics[i][2]:.6f} | "
                  f"RMSE {df_metrics[i][3]:.6f} MAE {df_metrics[i][4]:.6f} AUROC {df_metrics[i][5]:.6f} | "
                  f"P-Pea {df_metrics[i][6]:.6f} P-Spe {df_metrics[i][7]:.6f}\033[0m")
            log_file.write(f"{time.strftime('%Y-%m-%d %H-%M-%S')} | [val_{mode[:3]}] "
                           f"A-Pea {df_metrics[i][1]:.6f} A-Spe {df_metrics[i][2]:.6f} | "
                           f"RMSE {df_metrics[i][3]:.6f} MAE {df_metrics[i][4]:.6f} AUROC {df_metrics[i][5]:.6f} | "
                           f"P-Pea {df_metrics[i][6]:.6f} P-Spe {df_metrics[i][7]:.6f}\n")
    log_file.flush()

    for fold in range(args.num_cvfolds):
        _, _, scheduler = cv_mgr.get(fold)
        scheduler.step(np.mean(val_loss_list))

    return df_metrics


def pointmut_analysis():
    results = []

    with torch.no_grad():
        for batch in tqdm(mutloader):
            batch = recursive_to(batch, device)

            for fold in range(args.num_cvfolds):
                model, _, _ = cv_mgr.get(fold)
                model.eval()

                if args.pre_epoch != 0:
                    _, output_dict = model(batch, vae_model)
                else:
                    _, output_dict = model(batch)

                for mutstr, ddG_pred in zip(batch['mutstr'], output_dict['ddG_pred'].cpu().tolist()):
                    results.append({
                        'mutstr': mutstr,
                        'ddG_pred': ddG_pred,
                    })

    results = pd.DataFrame(results)
    results = results.groupby('mutstr').mean().reset_index()
    results['rank'] = results['ddG_pred'].rank() / len(results)
    if 'interest' in config and config.interest:
        print(results[results['mutstr'].isin(config.interest)])

    print("\033[0;30;43m {} | TH31W {:.5f} AH53F {:.5f} NH57L {:.5f} RH103M {:.5f} LH104F {:.5f}\033[0m".format(
        time.strftime("%Y-%m-%d %H-%M-%S"),
        results['rank'][416], results['rank'][3], results['rank'][294], results['rank'][352], results['rank'][232]))
    log_file.write("{} | TH31W {:.5f} AH53F {:.5f} NH57L {:.5f} RH103M {:.5f} LH104F {:.5f}\n".format(
        time.strftime("%Y-%m-%d %H-%M-%S"),
        results['rank'][416], results['rank'][3], results['rank'][294], results['rank'][352], results['rank'][232]))
    log_file.flush()

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_cvfolds', type=int, default=3)
    parser.add_argument('--patch_size', type=int, default=128)

    parser.add_argument('--node_feat_dim', type=int, default=256)
    parser.add_argument('--pair_feat_dim', type=int, default=64)
    parser.add_argument('--num_layers', type=int, default=4)

    parser.add_argument('--knn', type=int, default=12)
    parser.add_argument('--cutoff', type=float, default=15.0)
    parser.add_argument('--num_embeddings', type=int, default=512)
    parser.add_argument('--loss_weight', type=float, default=0.005)
    parser.add_argument('--loss_weight_1D', type=float, default=0.1)
    parser.add_argument('--loss_weight_2D', type=float, default=0.1)
    parser.add_argument('--loss_weight_3D', type=float, default=0.1)
    parser.add_argument('--commitment_cost', type=float, default=0.25)
    parser.add_argument('--mask_ratio', type=float, default=0.1)

    parser.add_argument('--pre_epoch', type=int, default=2000)
    parser.add_argument('--max_epoch', type=int, default=10000)
    parser.add_argument('--val_freq', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--device', type=str, default='cuda:1')
    parser.add_argument('--dataset', type=str, default='SKEMPI_v2', choices=['SKEMPI_v2', 'S1131', 'M1707'])
    parser.add_argument('--vae_ckpt', type=str,
                        default=str(MARS_DDG_ROOT / 'checkpoints' / 'vae_model.ckpt'))
    parser.add_argument('--ckpt_path', type=str, default=None)
    parser.add_argument('--data_dir', type=str, default=str(DATA_DIR))
    parser.add_argument('--output_dir', type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--rebuild_cache', action='store_true')
    args = parser.parse_args()
    device = torch.device(args.device if (not args.device.startswith('cuda') or torch.cuda.is_available()) else 'cpu')
    microenvironment_lib.device = device
    param_s = args.__dict__
    config, _ = load_config(DATA_DIR / '7FAE_RBD_Fv_mutation.yml')
    config.data_dir = args.data_dir
    config.patch_size = args.patch_size

    set_seed(args.seed)

    timestamp = time.strftime("%Y-%m-%d %H-%M-%S") + f"-%3d" % ((time.time() - int(time.time())) * 1000)
    save_dir = os.path.join(args.output_dir, timestamp)
    check_dir(os.path.join(save_dir, 'checkpoint'))
    log_file = open(os.path.join(save_dir, "train_log.txt"), 'a+')
    save_code(save_dir)
    with open(os.path.join(save_dir, 'train_config.json'), 'w') as fout:
        json.dump(args.__dict__, fout, indent=2)

    print('Loading datasets...')
    dataloader = SkempiDatasetManager(config=args, num_cvfolds=args.num_cvfolds, num_workers=args.num_workers)
    mutloader = get_SARS_data(args.batch_size, config)

    # pretrainloader = get_pretrain_data(args,num_workers=4)

    print('Building model...')
    cv_mgr = CrossValidation(config=args, num_cvfolds=args.num_cvfolds, model_factory=MARSDDG).to(device)

    if param_s['ckpt_path'] is not None:
        args.max_epoch = 1

    if args.pre_epoch != 0:

        vae_model = MixedSemanticCodebook(args).to(device)
        discriminator_1D = SequenceDiscriminator(input_dim=22).to(device)
        discriminator_2D = AngularDiscriminator(input_dim=91).to(device)
        discriminator_3D = SpatialDiscriminator().to(device)
        vae_optimizer = torch.optim.Adam(vae_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        discriminator_1D_optimizer = torch.optim.Adam(discriminator_1D.parameters(), lr=args.lr,
                                                      weight_decay=args.weight_decay)
        discriminator_2D_optimizer = torch.optim.Adam(discriminator_2D.parameters(), lr=args.lr,
                                                      weight_decay=args.weight_decay)
        discriminator_3D_optimizer = torch.optim.Adam(discriminator_3D.parameters(), lr=args.lr,
                                                      weight_decay=args.weight_decay)

        for epoch in range(1, args.pre_epoch + 1):
            pretrain(epoch, vae_model, vae_optimizer, discriminator_1D, discriminator_1D_optimizer, discriminator_2D,
                     discriminator_2D_optimizer, discriminator_3D, discriminator_3D_optimizer)

        for p in vae_model.parameters():
            p.requires_grad_(False)

        torch.save(vae_model.state_dict(), os.path.join(save_dir, 'checkpoint', f'vae_model.ckpt'))

    else:
        vae_model = MixedSemanticCodebook(args).to(device)
        vae_model.load_state_dict(torch.load(args.vae_ckpt, map_location=device))
        vae_model.eval()
        for p in vae_model.parameters():
            p.requires_grad_(False)

    for epoch in range(1, args.max_epoch + 1):
        train(epoch)
        if epoch % args.val_freq == 0:
            metrics = validate()
            # res_ranks = pointmut_analysis()
    torch.save(cv_mgr.state_dict(), os.path.join(save_dir, 'checkpoint', f'ddg_model.ckpt'))

    if param_s['ckpt_path'] is None:
        cv_mgr.load_state_dict(torch.load(os.path.join(save_dir, 'checkpoint', f'ddg_model.ckpt')))
    else:
        cv_mgr.load_state_dict(torch.load(param_s['ckpt_path']))
    res_ranks = pointmut_analysis()
    metrics = validate(save=True)

    # ========== 修正指标计算逻辑 ==========
    if args.dataset == 'S1131':
        # S1131仅计算single模式的best_valid_metric
        best_valid_metric = metrics[0][1] + metrics[0][2] - metrics[0][3] - metrics[0][4] + metrics[0][5] + metrics[0][
            6] + metrics[0][7]
    elif args.dataset == 'M1707':
        # M1707仅计算multiple模式的best_valid_metric
        best_valid_metric = metrics[0][1] + metrics[0][2] - metrics[0][3] - metrics[0][4] + metrics[0][5] + metrics[0][
            6] + metrics[0][7]
    elif args.dataset == 'SKEMPI_v2':
        # SKEMPI_v2用all模式计算best_valid_metric
        best_valid_metric = metrics[0][1] + metrics[0][2] - metrics[0][3] - metrics[0][4] + metrics[0][5] + metrics[0][
            6] + metrics[0][7]

    outFile = open(MARS_DDG_ROOT / 'PerformMetrics.csv', 'a+', newline='')
    writer = csv.writer(outFile, dialect='excel')

    results = [timestamp]
    for v, k in param_s.items():
        results.append(k)

    # ========== 按数据集写入指标 ==========
    if args.dataset == 'S1131':
        # S1131写入single模式指标
        results.append(str(metrics[0][6] + metrics[0][7]))
        results.append(str(best_valid_metric))
        results.append(metrics[0][-1])
        for j in range(1, 8):
            results.append(str(metrics[0][j]))
    elif args.dataset == 'M1707':
        # M1707写入multiple模式指标
        results.append(str(metrics[0][6] + metrics[0][7]))
        results.append(str(best_valid_metric))
        results.append(metrics[0][-1])
        for j in range(1, 8):
            results.append(str(metrics[0][j]))
    elif args.dataset == 'SKEMPI_v2':
        # SKEMPI_v2写入三种模式指标
        for i in range(3):
            if i == 0:
                results.append(str(metrics[0][6] + metrics[0][7]))
                results.append(str(best_valid_metric))
            results.append(metrics[i][-1])
            for j in range(1, 8):
                results.append(str(metrics[i][j]))

    writer.writerow(results)
    outFile.close()
    log_file.close()
