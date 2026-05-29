"""
DARTS + Evolution 两阶段搜索训练脚本
"""

import os
import numpy as np
import argparse
import json
from pathlib import Path

import torch
from thop import profile
from ultralytics import YOLO
from ultralytics.nn.darts_evolution_searcher import DARTSEvolutionSearcher
from ultralytics.utils import LOGGER

parser = argparse.ArgumentParser("DARTS + Evolution Two-Stage Search")

# 基础训练参数
parser.add_argument('--model', type=str, default='/home/zsq/code/DE_NAS251115/yolo11n.yaml', help='Path to model YAML')
parser.add_argument('--data', type=str, default='/home/zsq/code/yolo_fussion_nas/m3fd.yaml', help='Path to dataset YAML')
parser.add_argument('--imgsz', type=int, default=640, help='Image size')
parser.add_argument('--batch', type=int, default=32, help='Batch size')
parser.add_argument('--device', type=str, default='0', help='CUDA device id or "cpu"')
parser.add_argument('--optimizer', type=str, default='SGD', help='Optimizer type')
parser.add_argument('--project', type=str, default='runs/train', help='Project directory')
parser.add_argument('--name', type=str, default='darts_evolution', help='Name for this run')

# DARTS参数
parser.add_argument('--unrolled', action='store_true', default=True, help='Use unrolled optimization')
parser.add_argument('--learning_rate', type=float, default=0.025, help='init learning rate')
parser.add_argument('--learning_rate_min', type=float, default=0.001, help='min learning rate')
parser.add_argument('--momentum', type=float, default=0.9, help='momentum')
parser.add_argument('--weight_decay', type=float, default=3e-4, help='weight decay')
parser.add_argument('--grad_clip', type=float, default=5, help='gradient clipping')
parser.add_argument('--arch_learning_rate', type=float, default=3e-4, help='learning rate for arch encoding')
parser.add_argument('--arch_weight_decay', type=float, default=1e-3, help='weight decay for arch encoding')
parser.add_argument('--beta_learning_rate', type=float, default=1e-3, help='learning rate for beta')
parser.add_argument('--beta_weight_decay', type=float, default=1e-3, help='weight decay for beta')

# 两阶段搜索参数
parser.add_argument('--search_generations', type=int, default=5, help='Number of search generations')
parser.add_argument('--darts_epochs', type=int, default=100, help='Epochs per DARTS iteration (default: 2000, same as original training)')
parser.add_argument('--darts_save_interval', type=int, default=100, help='Save DARTS candidate every N epochs (default: 100 for 2000 epochs)')
parser.add_argument('--evolution_iterations', type=int, default=10, help='Evolution iterations per generation')
parser.add_argument('--population_size', type=int, default=20, help='Evolution population size')
parser.add_argument('--mutation_rate', type=float, default=0.3, help='Mutation rate')
parser.add_argument('--mutation_sigma', type=float, default=0.1, help='Mutation sigma')
parser.add_argument('--top_k_candidates', type=int, default=5, help='Top-k DARTS candidates for evolution')
parser.add_argument('--search_dir', type=str, default='runs/search', help='Search results directory')

parser.add_argument("--patience", type=int, default=0, help="early stopping patience (0 to disable)")

# 复杂度统计参数
parser.add_argument('--profile_imgsz', type=int, default=640, help='Image size for model complexity profiling')
parser.add_argument('--skip_profile', action='store_true', help='Skip params/FLOPs profiling')

args = parser.parse_args()


def create_validator_wrapper(model):
    """创建验证器包装函数"""
    def validate():
        # 执行验证
        val_metrics = model.val()
        # 获取fitness分数
        if isinstance(val_metrics, dict):
            fitness = val_metrics.get('fitness', 0.0)
        else:
            # 如果没有fitness，尝试从metrics中计算
            fitness = 0.0
            if hasattr(val_metrics, 'fitness'):
                fitness = val_metrics.fitness
        return val_metrics, fitness
    return validate


def profile_model_complexity(model, args):
    """使用 Ultralytics 官方接口 + 手动统计 + THOP 统计参数量和 FLOPs。"""
    if args.skip_profile:
        LOGGER.info("Skipping model complexity profiling (--skip_profile enabled)")
        return

    try:
        imgsz = args.profile_imgsz
        # 兼容 args.device: '0' / '0,1' / 'cpu'
        device = "cpu"
        if isinstance(args.device, str) and args.device.lower() != "cpu" and torch.cuda.is_available():
            first_gpu = args.device.split(",")[0].strip()
            device = f"cuda:{first_gpu}" if first_gpu.isdigit() else "cuda"

        m = model.model.to(device).eval()

        LOGGER.info("\n" + "=" * 80)
        LOGGER.info(f"Model Complexity Profiling (imgsz={imgsz}, device={device})")

        # 1) 官方快速统计
        try:
            model.info(detailed=True, verbose=True, imgsz=imgsz)
        except Exception as e:
            LOGGER.warning(f"model.info profiling failed: {e}")

        # 2) 手动统计参数量
        total_params = sum(p.numel() for p in m.parameters())
        trainable_params = sum(p.numel() for p in m.parameters() if p.requires_grad)

        LOGGER.info("\n[Manual Count]")
        LOGGER.info(f"Total params: {total_params / 1e6:.3f} M")
        LOGGER.info(f"Trainable params: {trainable_params / 1e6:.3f} M")

        # 3) THOP 统计 MACs/FLOPs
        try:
            dummy = torch.randn(1, 3, imgsz, imgsz).to(device)
            macs, params = profile(m, inputs=(dummy,), verbose=False)

            LOGGER.info("\n[THOP]")
            LOGGER.info(f"Params: {params / 1e6:.3f} M")
            LOGGER.info(f"MACs:   {macs / 1e9:.3f} G")
            LOGGER.info(f"FLOPs~: {2 * macs / 1e9:.3f} G")
        except Exception as e:
            LOGGER.warning(f"THOP profiling failed: {e}")

        LOGGER.info("=" * 80 + "\n")
    except Exception as e:
        LOGGER.warning(f"Model complexity profiling skipped due to error: {e}")



def main():
    # 保存参数到 JSON 文件
    with open('fussion.json', 'w') as f:
        json.dump(vars(args), f, indent=4)
    
    # 实例化模型
    model = YOLO(model=args.model)

    # 训练前统计当前模型复杂度
    profile_model_complexity(model, args)
    
    # 创建两阶段搜索器
    searcher = DARTSEvolutionSearcher(
        model=model.model,  # 获取底层PyTorch模型
        args=args,
        darts_epochs=args.darts_epochs,
        evolution_iterations=args.evolution_iterations,
        population_size=args.population_size,
        mutation_rate=args.mutation_rate,
        mutation_sigma=args.mutation_sigma,
        top_k_candidates=args.top_k_candidates,
        search_dir=args.search_dir
    )
    
    LOGGER.info("=" * 80)
    LOGGER.info("Starting DARTS + Evolution Two-Stage Search")
    LOGGER.info(f"Search Generations: {args.search_generations}")
    LOGGER.info(f"DARTS Epochs per iteration: {args.darts_epochs} (same as original training)")
    LOGGER.info(f"DARTS Save Interval: every {args.darts_save_interval} epochs")
    LOGGER.info(f"Evolution Iterations: {args.evolution_iterations}")
    LOGGER.info(f"Population Size: {args.population_size}")
    LOGGER.info("=" * 80)
    
    # 外层循环：多代搜索
    for generation in range(args.search_generations):
        LOGGER.info(f"\n{'='*80}")
        LOGGER.info(f"Generation {generation + 1}/{args.search_generations}")
        LOGGER.info(f"{'='*80}\n")
        
        # ========== 第一阶段：DARTS搜索 ==========
        LOGGER.info(f"[Generation {generation + 1}] Phase 1: DARTS Search")
        searcher.darts_candidates = []  # 清空当前代的DARTS候选
        
        # DARTS训练
        # 为了在训练过程中保存候选，我们需要在训练开始前设置searcher
        # 由于YOLO的封装，我们需要使用回调或者直接创建trainer
        # 这里我们使用一个技巧：通过monkey patch在trainer创建后立即设置属性
        
        # 保存原始的_smart_load方法
        original_smart_load = model._smart_load
        
        def patched_smart_load(name):
            """Patch _smart_load to set searcher after trainer creation"""
            result = original_smart_load(name)
            if name == "trainer":
                # 返回一个包装函数，在trainer创建后设置属性
                original_trainer_class = result
                
                class WrappedTrainer(original_trainer_class):
                    def __init__(self, *trainer_args, **trainer_kwargs):
                        super().__init__(*trainer_args, **trainer_kwargs)
                        # 在trainer初始化后立即设置searcher和参数
                        self.darts_searcher = searcher
                        self.current_generation = generation
                        self.darts_save_interval = args.darts_save_interval
                        LOGGER.info(f"DARTS searcher attached to trainer for generation {generation + 1}")
                
                return WrappedTrainer
            return result
        
        # 临时替换_smart_load方法
        model._smart_load = patched_smart_load
        
        try:
            # 执行训练
            train_results = model.train(
                data=args.data,
                imgsz=args.imgsz,
                epochs=args.darts_epochs,
                batch=args.batch,
                device=args.device,
                optimizer=args.optimizer,
                project=args.project,
                name=f"{args.name}_gen{generation}_darts",
                patience=args.patience,
                verbose=False  # 减少输出
            )
        finally:
            # 恢复原始的_smart_load方法
            model._smart_load = original_smart_load
        
        # 获取当前模型的适应度
        val_metrics = model.val()
        if isinstance(val_metrics, dict):
            fitness = val_metrics.get('fitness', 0.0)
        else:
            # 尝试从metrics对象获取fitness
            fitness = getattr(val_metrics, 'fitness', 0.0)
            if fitness == 0.0:
                # 如果没有fitness，尝试从其他指标计算
                # 通常fitness是mAP的加权组合
                if hasattr(val_metrics, 'metrics'):
                    metrics_dict = val_metrics.metrics
                    if isinstance(metrics_dict, dict):
                        # 尝试获取mAP50-95作为fitness
                        fitness = metrics_dict.get('metrics/mAP50-95(B)', 
                                                   metrics_dict.get('mAP50-95', 0.0))
        
        # 保存DARTS候选（训练结束后）
        searcher.save_darts_candidate(
            generation=generation,
            iteration=args.darts_epochs,
            fitness=fitness
        )
        
        LOGGER.info(f"[Generation {generation + 1}] DARTS Search completed. Fitness: {fitness:.4f}")
        
        # 如果训练过程中有保存的候选（通过trainer回调），这里也会被包含
        # 但我们主要依赖训练结束后的保存
        
        # ========== 第二阶段：进化搜索 ==========
        LOGGER.info(f"\n[Generation {generation + 1}] Phase 2: Evolution Search")
        
        # 从DARTS候选中选择top-k
        top_k_candidates = searcher.select_top_k_darts_candidates(args.top_k_candidates)
        LOGGER.info(f"Selected {len(top_k_candidates)} top DARTS candidates for evolution")
        
        if len(top_k_candidates) == 0:
            LOGGER.warning("No DARTS candidates available, skipping evolution")
            continue
        
        # 初始化进化种群
        searcher.initialize_evolution_population(top_k_candidates)
        LOGGER.info(f"Evolution population initialized with {len(searcher.evolution_population)} individuals")
        
        # 进化迭代
        best_evolution_fitness = 0.0
        for evo_iter in range(args.evolution_iterations):
            LOGGER.info(f"  Evolution iteration {evo_iter + 1}/{args.evolution_iterations}")
            
            # 创建验证器
            validator = create_validator_wrapper(model)
            
            # 执行进化步骤
            best_candidate = searcher.evolution_step(validator, generation)
            
            if best_candidate.fitness > best_evolution_fitness:
                best_evolution_fitness = best_candidate.fitness
                searcher.best_candidate = best_candidate
            
            LOGGER.info(f"    Best fitness: {best_candidate.fitness:.4f}")
        
        LOGGER.info(f"[Generation {generation + 1}] Evolution completed. Best fitness: {best_evolution_fitness:.4f}")
        
        # ========== 反馈机制：将进化结果反馈给下一轮DARTS ==========
        if searcher.best_candidate is not None:
            LOGGER.info(f"\n[Generation {generation + 1}] Feedback: Updating model with best evolution candidate")
            searcher.feedback_to_darts(searcher.best_candidate)
            
            # 将最优候选的架构参数设置到模型中，作为下一代的初始化
            searcher.set_arch_params(
                searcher.best_candidate.alphas,
                searcher.best_candidate.betas
            )
            LOGGER.info("Model architecture updated for next generation")
        
        # 保存搜索历史
        searcher.save_search_history(generation)
        
        # 保存当前最优模型
        if searcher.best_candidate is not None:
            best_model_path = Path(args.search_dir) / f"best_model_gen{generation}.pt"
            model.save(str(best_model_path))
            LOGGER.info(f"Best model saved to {best_model_path}")
    
    # 最终结果
    final_best = searcher.get_best_candidate()
    if final_best is not None:
        LOGGER.info("\n" + "=" * 80)
        LOGGER.info("Search Completed!")
        LOGGER.info(f"Best Fitness: {final_best.fitness:.4f}")
        LOGGER.info(f"Best Generation: {final_best.generation}")
        LOGGER.info("=" * 80)
        
        # 加载最优模型
        searcher.set_arch_params(final_best.alphas, final_best.betas)
        final_model_path = Path(args.search_dir) / "final_best_model.pt"
        model.save(str(final_model_path))
        LOGGER.info(f"Final best model saved to {final_model_path}")
    
    # 生成可视化结果
    try:
        from ultralytics.nn.search_utils import plot_search_history, analyze_architecture_distribution, export_best_architecture
        LOGGER.info("\nGenerating search analysis and visualizations...")
        plot_search_history(args.search_dir)
        analyze_architecture_distribution(args.search_dir)
        export_best_architecture(args.search_dir)
        LOGGER.info("Analysis completed!")
    except Exception as e:
        LOGGER.warning(f"Failed to generate visualizations: {e}")


if __name__ == '__main__':
    main()

