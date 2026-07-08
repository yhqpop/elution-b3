"""Elution Evolutionary Optimizer — 遗传进化算法引擎。

设计哲学：
  真正的进化不是线性的"修改→评估→保留/回滚"，
  而是基于种群的遗传算法：选择→交叉→变异→适应度评估→迭代。

架构：
  Gene            — 单个可进化的参数/配置
  Genome          — 一组基因的编码（一个完整的个体）
  Population      — 种群管理：繁殖、选择、多样性维护
  EvolutionaryOptimizer — 遗传算法主循环

基因编码示例：
  {
    "temperature": 0.7,          # 推理温度
    "max_tokens": 16384,          # 最大输出 token
    "reasoning_mode": "cot",     # 推理模式
    "prompt_template": "...",    # 提示词模板 ID
    "tool_strategy": "balanced", # 工具使用策略
    "compression_threshold": 0.8, # 压缩触发阈值
    "context_awareness": 0.5,    # 上下文感知深度
  }

Usage:
    optimizer = EvolutionaryOptimizer()
    optimizer.initialize_population(size=10)
    best = optimizer.run_generation(fitness_func=my_fitness)
    # best.genome 包含优化后的最佳配置
"""

from __future__ import annotations

import copy
import json
import logging
import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

ELUTION_DIR = Path.home() / ".elution"
POPULATION_PATH = ELUTION_DIR / "evolutionary_population.json"


# ============================================================================
# 基因空间定义 — 所有可进化的参数
# ============================================================================

# 基因定义：{基因名: (最小值, 最大值, 是否连续, 突变步长)}
GENE_SPACE: Dict[str, Tuple[float, float, bool, float]] = {
    "temperature":          (0.0, 2.0,   True,  0.1),
    "max_tokens":           (512, 32768,  True,  1024),
    "reasoning_mode":       (0.0, 4.0,   False, 1.0),  # 离散: 0=cot,1=brief,2=step,3=tool,4=direct
    "compression_threshold":(0.3, 1.0,   True,  0.05),
    "context_awareness":    (0.0, 1.0,   True,  0.1),
    "tool_call_frequency":  (0.1, 1.0,   True,  0.1),
    "error_recovery_level": (0.0, 1.0,   True,  0.1),
    "exploration_rate":     (0.0, 0.5,   True,  0.05),
    "verbosity":            (0.0, 1.0,   True,  0.1),
}

REASONING_MODES = ["cot", "brief", "step_by_step", "tool_heavy", "direct"]


# ============================================================================
# 基因型与表型
# ============================================================================

@dataclass
class Genome:
    """基因型 — 一个个体的完整基因编码。

    基因值可以是连续浮点数或离散标签。
    离散值用浮点数编码，通过 decode() 转换为实际值。
    """
    genes: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        """填充缺失基因为默认值。"""
        for name, (min_val, max_val, _, _) in GENE_SPACE.items():
            if name not in self.genes:
                self.genes[name] = (min_val + max_val) / 2.0

    def encode(self) -> Dict[str, float]:
        """返回原始基因编码（浮点数向量）。"""
        return dict(self.genes)

    def decode(self) -> Dict[str, Any]:
        """解码为实际配置值。"""
        config: Dict[str, Any] = {}
        for name, value in self.genes.items():
            if name == "reasoning_mode":
                idx = max(0, min(len(REASONING_MODES) - 1, round(value)))
                config[name] = REASONING_MODES[idx]
            elif name == "max_tokens":
                config[name] = int(round(value / 256) * 256)  # 对齐到 256
            else:
                config[name] = round(value, 4)
        return config

    def mutate(self, rate: float = 0.3, magnitude: float = 0.5) -> "Genome":
        """变异 — 以一定概率随机扰动每个基因。

        Args:
            rate: 每个基因发生变异的概率 (0.0-1.0)
            magnitude: 变异幅度倍率 (0.0-1.0)

        Returns:
            变异后的新基因组
        """
        new_genes = dict(self.genes)

        for name, value in new_genes.items():
            if random.random() > rate:
                continue
            _, max_val, is_continuous, step = GENE_SPACE.get(name, (0.0, 1.0, True, 0.1))
            min_val, max_val_full, _, _ = GENE_SPACE.get(name, (0.0, 1.0, True, 0.1))
            max_val = max_val_full

            if is_continuous:
                # 连续值：高斯扰动
                delta = random.gauss(0, step * magnitude)
                new_genes[name] = max(min_val, min(max_val, value + delta))
            else:
                # 离散值：随机跳到相邻值
                max_discrete = max_val
                current = round(value)
                step_dir = random.choice([-1, 1])
                new_val = max(0, min(max_discrete, current + step_dir))
                new_genes[name] = float(new_val)

        return Genome(genes=new_genes)

    def crossover(self, other: "Genome", method: str = "uniform") -> Tuple["Genome", "Genome"]:
        """交叉 — 与另一个基因组产生子代。

        Args:
            other: 另一个亲本基因组
            method: 交叉方式 (uniform / single_point / average)

        Returns:
            两个子代基因组
        """
        child1_genes: Dict[str, float] = {}
        child2_genes: Dict[str, float] = {}

        gene_names = list(set(list(self.genes.keys()) + list(other.genes.keys())))

        if method == "uniform":
            # 均匀交叉：每个基因随机选择亲本
            for name in gene_names:
                v1 = self.genes.get(name, other.genes.get(name, 0.0))
                v2 = other.genes.get(name, self.genes.get(name, 0.0))
                if random.random() < 0.5:
                    child1_genes[name] = v1
                    child2_genes[name] = v2
                else:
                    child1_genes[name] = v2
                    child2_genes[name] = v1

        elif method == "single_point":
            # 单点交叉
            point = random.randint(1, len(gene_names) - 1)
            for i, name in enumerate(gene_names):
                v1 = self.genes.get(name, other.genes.get(name, 0.0))
                v2 = other.genes.get(name, self.genes.get(name, 0.0))
                if i < point:
                    child1_genes[name] = v1
                    child2_genes[name] = v2
                else:
                    child1_genes[name] = v2
                    child2_genes[name] = v1

        elif method == "average":
            # 平均值交叉：子代是亲本的平均值（带随机微调）
            for name in gene_names:
                v1 = self.genes.get(name, other.genes.get(name, 0.0))
                v2 = other.genes.get(name, self.genes.get(name, 0.0))
                avg = (v1 + v2) / 2.0
                child1_genes[name] = avg + random.uniform(-0.05, 0.05)
                child2_genes[name] = avg + random.uniform(-0.05, 0.05)
        else:
            raise ValueError(f"Unknown crossover method: {method}")

        return Genome(genes=child1_genes), Genome(genes=child2_genes)

    def distance_to(self, other: "Genome") -> float:
        """计算与另一个基因组的欧几里得距离。"""
        all_names = set(list(self.genes.keys()) + list(other.genes.keys()))
        squared_sum = 0.0
        for name in all_names:
            v1 = self.genes.get(name, 0.0)
            v2 = other.genes.get(name, 0.0)
            _, max_val, _, _ = GENE_SPACE.get(name, (0.0, 1.0, True, 0.1))
            # 归一化后计算距离
            norm_v1 = v1 / max_val if max_val > 0 else v1
            norm_v2 = v2 / max_val if max_val > 0 else v2
            squared_sum += (norm_v1 - norm_v2) ** 2
        return math.sqrt(squared_sum)

    @classmethod
    def random(cls) -> "Genome":
        """生成随机基因组。"""
        genes: Dict[str, float] = {}
        for name, (min_val, max_val, is_continuous, _) in GENE_SPACE.items():
            if is_continuous:
                genes[name] = random.uniform(min_val, max_val)
            else:
                genes[name] = float(random.randint(int(min_val), int(max_val)))
        return cls(genes=genes)

    def to_dict(self) -> Dict[str, float]:
        return dict(self.genes)

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "Genome":
        return cls(genes=data)


# ============================================================================
# 个体
# ============================================================================

@dataclass
class Individual:
    """种群中的一个个体。"""
    genome: Genome
    fitness: float = 0.0
    generation: int = 0
    age: int = 0
    is_elite: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "genome": self.genome.to_dict(),
            "fitness": self.fitness,
            "generation": self.generation,
            "age": self.age,
            "is_elite": self.is_elite,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Individual":
        return cls(
            genome=Genome.from_dict(data["genome"]),
            fitness=data.get("fitness", 0.0),
            generation=data.get("generation", 0),
            age=data.get("age", 0),
            is_elite=data.get("is_elite", False),
        )


# ============================================================================
# 种群
# ============================================================================

@dataclass
class Population:
    """进化种群。

    Args:
        individuals: 个体列表
        generation: 当前代数
        elite_size: 每代保留的精英个体数
    """
    individuals: List[Individual] = field(default_factory=list)
    generation: int = 0
    elite_size: int = 2

    @property
    def size(self) -> int:
        return len(self.individuals)

    @property
    def best(self) -> Optional[Individual]:
        """适应度最高的个体。"""
        if not self.individuals:
            return None
        return max(self.individuals, key=lambda ind: ind.fitness)

    @property
    def average_fitness(self) -> float:
        """种群平均适应度。"""
        if not self.individuals:
            return 0.0
        return sum(ind.fitness for ind in self.individuals) / len(self.individuals)

    @property
    def fitness_std(self) -> float:
        """适应度标准差（多样性指标）。"""
        if len(self.individuals) < 2:
            return 0.0
        avg = self.average_fitness
        variance = sum((ind.fitness - avg) ** 2 for ind in self.individuals) / len(self.individuals)
        return math.sqrt(variance)

    def add(self, individual: Individual) -> None:
        """添加个体到种群。"""
        individual.generation = self.generation
        self.individuals.append(individual)

    def select_parents(self, method: str = "tournament", tournament_size: int = 3) -> Tuple[Individual, Individual]:
        """选择两个亲本。

        Args:
            method: 选择方式 (tournament / roulette / rank)
            tournament_size: 锦标赛大小

        Returns:
            两个亲本个体
        """
        if method == "tournament":
            return self._tournament_select(tournament_size), self._tournament_select(tournament_size)
        elif method == "roulette":
            return self._roulette_select(), self._roulette_select()
        elif method == "rank":
            return self._rank_select(), self._rank_select()
        else:
            return self._tournament_select(tournament_size), self._tournament_select(tournament_size)

    def _tournament_select(self, k: int) -> Individual:
        """锦标赛选择。"""
        candidates = random.sample(self.individuals, min(k, len(self.individuals)))
        return max(candidates, key=lambda ind: ind.fitness)

    def _roulette_select(self) -> Individual:
        """轮盘赌选择。"""
        total = sum(ind.fitness for ind in self.individuals)
        if total <= 0:
            return random.choice(self.individuals)
        pick = random.uniform(0, total)
        current = 0.0
        for ind in self.individuals:
            current += ind.fitness
            if current >= pick:
                return ind
        return self.individuals[-1]

    def _rank_select(self) -> Individual:
        """排名选择。"""
        sorted_inds = sorted(self.individuals, key=lambda ind: ind.fitness)
        n = len(sorted_inds)
        # 排名越高被选中的概率越大
        ranks = list(range(1, n + 1))
        total_rank = sum(ranks)
        pick = random.uniform(0, total_rank)
        current = 0
        for i, ind in enumerate(sorted_inds):
            current += ranks[i]
            if current >= pick:
                return ind
        return sorted_inds[-1]

    def next_generation(
        self,
        population_size: int = 20,
        crossover_rate: float = 0.7,
        mutation_rate: float = 0.3,
        mutation_magnitude: float = 0.5,
    ) -> "Population":
        """产生新一代种群。

        Args:
            population_size: 种群大小
            crossover_rate: 交叉概率
            mutation_rate: 基因变异概率
            mutation_magnitude: 变异幅度

        Returns:
            新一代种群
        """
        if not self.individuals:
            return Population(generation=self.generation + 1)

        # 按适应度排序
        sorted_inds = sorted(self.individuals, key=lambda ind: ind.fitness, reverse=True)

        new_pop = Population(
            generation=self.generation + 1,
            elite_size=self.elite_size,
        )

        # 精英保留
        for i in range(min(self.elite_size, len(sorted_inds))):
            elite = Individual(
                genome=copy.deepcopy(sorted_inds[i].genome),
                fitness=0.0,  # 将在下次评估中更新
                generation=new_pop.generation,
                age=sorted_inds[i].age + 1,
                is_elite=True,
            )
            new_pop.add(elite)

        # 通过选择、交叉、变异产生后代
        while new_pop.size < population_size:
            parent1, parent2 = self.select_parents()

            if random.random() < crossover_rate:
                child1, child2 = parent1.genome.crossover(parent2.genome)
            else:
                child1, child2 = parent1.genome, parent2.genome

            child1 = child1.mutate(rate=mutation_rate, magnitude=mutation_magnitude)
            child2 = child2.mutate(rate=mutation_rate, magnitude=mutation_magnitude)

            new_pop.add(Individual(genome=copy.deepcopy(child1), fitness=0.0, generation=new_pop.generation))
            if new_pop.size < population_size:
                new_pop.add(Individual(genome=copy.deepcopy(child2), fitness=0.0, generation=new_pop.generation))

        return new_pop

    def to_dict(self) -> Dict[str, Any]:
        return {
            "generation": self.generation,
            "elite_size": self.elite_size,
            "individuals": [ind.to_dict() for ind in self.individuals],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Population":
        return cls(
            individuals=[Individual.from_dict(ind) for ind in data.get("individuals", [])],
            generation=data.get("generation", 0),
            elite_size=data.get("elite_size", 2),
        )


# ============================================================================
# EvolutionaryOptimizer — 遗传算法主引擎
# ============================================================================

class EvolutionaryOptimizer:
    """遗传进化优化器。

    维护一个配置种群，通过选择→交叉→变异→评估的迭代循环，
    自动发现最优的 Agent 配置参数。

    Args:
        population_size: 种群大小
        elite_size: 每代保留的精英数
        crossover_rate: 交叉概率 (0.0-1.0)
        mutation_rate: 基因变异概率 (0.0-1.0)
        mutation_magnitude: 变异幅度 (0.0-1.0)
        convergence_threshold: 收敛判断阈值
        max_stagnation: 连续无改进的最大代数
    """

    def __init__(
        self,
        population_size: int = 20,
        elite_size: int = 2,
        crossover_rate: float = 0.7,
        mutation_rate: float = 0.3,
        mutation_magnitude: float = 0.5,
        convergence_threshold: float = 0.001,
        max_stagnation: int = 10,
    ):
        self.population_size = population_size
        self.elite_size = elite_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_magnitude = mutation_magnitude
        self.convergence_threshold = convergence_threshold
        self.max_stagnation = max_stagnation

        self.population: Optional[Population] = None
        self.best_individual: Optional[Individual] = None
        self.fitness_history: List[float] = []
        self.stagnation_count = 0

    def initialize_population(self, size: Optional[int] = None) -> Population:
        """初始化随机种群。

        Args:
            size: 种群大小，None 使用配置值

        Returns:
            初始种群
        """
        pop_size = size or self.population_size
        pop = Population(
            generation=0,
            elite_size=self.elite_size,
        )

        for _ in range(pop_size):
            genome = Genome.random()
            pop.add(Individual(genome=genome, fitness=0.0, generation=0))

        self.population = pop
        logger.debug("Initialized population: size=%d", pop_size)

        return pop

    def load_or_initialize(self, size: Optional[int] = None) -> Population:
        """从磁盘加载种群，若不存在则初始化。"""
        loaded = self._load_population()
        if loaded and loaded.individuals:
            self.population = loaded
            self.fitness_history = []
            logger.debug("Loaded existing population: gen=%d, size=%d", loaded.generation, loaded.size)
            return loaded
        return self.initialize_population(size)

    def run_generation(
        self,
        fitness_func: Callable[[Genome], float],
    ) -> Individual:
        """运行一代进化：评估 → 选择 → 交叉 → 变异。

        Args:
            fitness_func: 适应度函数，接收 Genome 返回 0.0-1.0 分数

        Returns:
            当代最佳个体
        """
        if self.population is None:
            self.load_or_initialize()

        pop = self.population
        assert pop is not None

        # 1. 评估所有未评估的个体
        for ind in pop.individuals:
            if ind.fitness <= 0.0 or ind.generation < pop.generation:
                try:
                    ind.fitness = max(0.0, min(1.0, float(fitness_func(ind.genome))))
                except Exception as e:
                    logger.warning("Fitness eval failed for individual: %s", e)
                    ind.fitness = 0.0

        # 2. 更新最佳个体
        current_best = pop.best
        if current_best:
            if self.best_individual is None or current_best.fitness > self.best_individual.fitness:
                self.best_individual = copy.deepcopy(current_best)
                self.stagnation_count = 0
            else:
                self.stagnation_count += 1

        # 3. 记录适应度历史
        if current_best:
            self.fitness_history.append(current_best.fitness)

        # 4. 生成新一代
        if pop.generation == 0 or self.stagnation_count < self.max_stagnation:
            self.population = pop.next_generation(
                population_size=self.population_size,
                crossover_rate=self.crossover_rate,
                mutation_rate=self.mutation_rate,
                mutation_magnitude=self.mutation_magnitude,
            )

        # 5. 持久化
        self._save_population()

        avg_fitness = pop.average_fitness
        std_fitness = pop.fitness_std

        logger.debug(
            "Evolutionary gen %d: best=%.4f avg=%.4f std=%.4f pop=%d",
            pop.generation,
            current_best.fitness if current_best else 0.0,
            avg_fitness, std_fitness,
            pop.size,
        )

        return current_best if current_best else pop.individuals[0]

    def is_converged(self) -> bool:
        """检查进化是否收敛。"""
        if len(self.fitness_history) < 5:
            return False
        recent = self.fitness_history[-5:]
        return max(recent) - min(recent) < self.convergence_threshold

    def get_best_config(self) -> Dict[str, Any]:
        """返回最佳个体的解码配置。"""
        if self.best_individual is None:
            return Genome.random().decode()
        return self.best_individual.genome.decode()

    def reset(self) -> None:
        """重置优化器（清空种群和历史）。"""
        self.population = None
        self.best_individual = None
        self.fitness_history = []
        self.stagnation_count = 0

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _save_population(self) -> None:
        """保存种群到磁盘。"""
        if self.population is None:
            return
        ELUTION_DIR.mkdir(parents=True, exist_ok=True)
        data = {
            "population": self.population.to_dict(),
            "best": self.best_individual.to_dict() if self.best_individual else None,
            "fitness_history": self.fitness_history,
        }
        POPULATION_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_population(self) -> Optional[Population]:
        """从磁盘加载种群。"""
        if not POPULATION_PATH.exists():
            return None
        try:
            data = json.loads(POPULATION_PATH.read_text(encoding="utf-8"))
            pop = Population.from_dict(data.get("population", {}))
            best_data = data.get("best")
            if best_data:
                self.best_individual = Individual.from_dict(best_data)
            self.fitness_history = data.get("fitness_history", [])
            return pop
        except (json.JSONDecodeError, Exception) as e:
            logger.warning("Failed to load population: %s", e)
            return None


def _adaptive_mutation_rate(self, generation, recent_success_rate):
    """Dynamically adjust mutation rate based on optimization progress"""
    base_rate = self.config.get('mutation_rate', 0.1)
    
    # Increase exploration when success rate is low
    if recent_success_rate < 0.3:
        return min(base_rate * 1.5, 0.3)
    # Decrease exploration when converging
    elif recent_success_rate > 0.7:
        return max(base_rate * 0.7, 0.05)
    return base_rate

def _check_diversity(self, population):
    """Check population diversity to prevent premature convergence"""
    if len(population) < 2:
        return 1.0
    
    # Calculate pairwise distances
    distances = []
    for i in range(len(population)):
        for j in range(i + 1, len(population)):
            dist = self._calculate_distance(population[i], population[j])
            distances.append(dist)
    
    return np.mean(distances) if distances else 0.0

def _inject_diversity(self, population, diversity_score):
    """Inject random individuals when diversity is too low"""
    if diversity_score < 0.2 and len(population) < self.config.get('max_population', 50):
        num_new = max(2, int(len(population) * 0.2))
        for _ in range(num_new):
            random_individual = self._generate_random_individual()
            population.append(random_individual)
    return population



class DiversityPenaltyCalculator:
    """
    Calculates a penalty score for evolution targets that have been modified 
    too frequently recently, encouraging exploration of other system parts.
    This helps prevent the evolution engine from getting stuck in a local optimum 
    by over-modifying a single module (e.g., context_manager).
    """
    def __init__(self, recent_history, decay_factor=0.1, max_lookback=10):
        self.recent_history = recent_history[-max_lookback:] if recent_history else []
        self.decay_factor = decay_factor
        
    def calculate_penalty(self, target_file):
        """
        Returns a penalty score between 0 and 1.
        Higher score means the file has been modified recently often, 
        so it should be deprioritized in favor of exploration.
        """
        count = 0
        for i, event in enumerate(self.recent_history):
            target = event.get('target_module', '')
            # Check exact match or if target_file is contained in the target path
            if target == target_file or target.endswith(target_file) or target_file in target:
                # More recent modifications (lower i) have higher weight
                weight = (1.0 - (i * self.decay_factor))
                count += weight
        
        # Cap penalty at 0.5 to not completely block hot modules if they need critical fixes
        return min(count * 0.1, 0.5)


import math
import time

class EvolutionDiversityTracker:
    """
    Tracks recent evolutions to calculate a diversity penalty.
    Prevents over-evolving the same module by penalizing recent changes to the same file.
    """
    def __init__(self):
        self.evolution_history = [] 

    def record_evolution(self, file_path):
        self.evolution_history.append({
            "timestamp": time.time(),
            "file_path": file_path
        })
        if len(self.evolution_history) > 100:
            self.evolution_history.pop(0)

    def get_diversity_penalty(self, file_path, decay_rate=0.05, max_penalty=0.6):
        """
        Returns a penalty score (0 to 1) for evolving a specific file.
        Higher penalty means less likely to be chosen.
        Uses exponential decay based on time since last evolution.
        """
        recent_evols = [
            e for e in self.evolution_history 
            if e["file_path"] == file_path
        ]
        if not recent_evols:
            return 0.0
        
        now = time.time()
        weighted_score = 0
        for e in recent_evols:
            time_diff = now - e["timestamp"]
            weight = math.exp(-decay_rate * time_diff)
            weighted_score += weight
            
        penalty = min(weighted_score, max_penalty) / max_penalty
        return penalty