import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import VotingClassifier
import time
from tqdm import tqdm
from joblib import Parallel, delayed
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIGURAÇÕES OTIMIZADAS ====================
POPULATION_SIZE = 250
GENERATIONS = 150
CROSSOVER_RATE = 0.85
MUTATION_RATE_INITIAL = 0.03
MUTATION_RATE_MAX = 0.12
ELITISM_COUNT = 25
TOURNAMENT_SIZE = 5
N_RUNS = 20
RANDOM_STATE = 42
N_JOBS = -1
EARLY_STOP_PATIENCE = 40

# REGULARIZAÇÃO
FEATURE_PENALTY = 0.002  # Penaliza features extras

# ENSEMBLE
USE_ENSEMBLE = True
N_BEST_FOR_ENSEMBLE = 3

np.random.seed(RANDOM_STATE)
sns.set_style("whitegrid")

# ==================== CARREGAMENTO DE DADOS ====================
def load_and_split_data():
    """Carrega Breast Cancer e faz split 60/20/20"""
    data = load_breast_cancer()
    X, y = data.data, data.target
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=RANDOM_STATE, stratify=y
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp
    )
    
    print(f"Dataset: {X.shape[0]} amostras, {X.shape[1]} features")
    print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, data.feature_names

# ==================== FUNÇÕES AUXILIARES ====================
def evaluate_single_chromosome_simple(chromosome, X_train, y_train, X_val, y_val):
    """
    Avaliação simples usando validação + regularização.
    Fitness = acc_val - pequena penalização pelo nº de features.
    """
    selected_features = np.where(chromosome == 1)[0]
    n_features_selected = len(selected_features)
    
    if n_features_selected == 0:
        return 0.0
    
    X_train_selected = X_train[:, selected_features]
    X_val_selected = X_val[:, selected_features]
    
    knn = KNeighborsClassifier()
    knn.fit(X_train_selected, y_train)
    y_pred = knn.predict(X_val_selected)
    
    val_acc = accuracy_score(y_val, y_pred)
    
    # Regularização leve por nº de features
    feature_ratio = n_features_selected / 30  # 30 = total de atributos
    regularization_penalty = FEATURE_PENALTY * feature_ratio
    fitness = val_acc - regularization_penalty
    
    return max(0.0, fitness)

def calculate_diversity(population):
    """Calcula diversidade genética da população"""
    unique_chromosomes = len(set(map(tuple, population)))
    return unique_chromosomes / len(population)

# ==================== ALGORITMO GENÉTICO REFINADO ====================
class GeneticAlgorithmRefined:
    def __init__(self, n_features, pop_size, generations, X_train, y_train, X_val, y_val):
        self.n_features = n_features
        self.pop_size = pop_size
        self.generations = generations
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        
        # Mutation adaptativa
        self.mutation_rate = MUTATION_RATE_INITIAL
        self.generations_without_improvement = 0
        
        # Histórico
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.n_features_history = []
        self.diversity_history = []
        self.mutation_rate_history = []
        self.best_chromosome = None
        self.best_fitness = 0
        
    def initialize_population(self):
        """Inicialização inteligente com diversidade"""
        population = []
        
        # 40% com poucas features (5-10) - parsimonia
        for _ in range(int(self.pop_size * 0.4)):
            chromosome = np.zeros(self.n_features, dtype=int)
            n_select = np.random.randint(5, 11)
            selected_idx = np.random.choice(self.n_features, n_select, replace=False)
            chromosome[selected_idx] = 1
            population.append(chromosome)
        
        # 30% com features médias (10-15)
        for _ in range(int(self.pop_size * 0.3)):
            chromosome = np.zeros(self.n_features, dtype=int)
            n_select = np.random.randint(10, 16)
            selected_idx = np.random.choice(self.n_features, n_select, replace=False)
            chromosome[selected_idx] = 1
            population.append(chromosome)
        
        # 30% aleatório (diversidade)
        remaining = self.pop_size - len(population)
        for _ in range(remaining):
            chromosome = np.random.randint(0, 2, self.n_features)
            if chromosome.sum() == 0:
                chromosome[np.random.randint(0, self.n_features)] = 1
            population.append(chromosome)
        
        return np.array(population)
    
    def evaluate_population_parallel(self, population):
        """Avalia população em paralelo usando validação + regularização"""
        fitness_scores = Parallel(n_jobs=N_JOBS, backend='loky')(
            delayed(evaluate_single_chromosome_simple)(
                chromo, self.X_train, self.y_train, self.X_val, self.y_val
            )
            for chromo in population
        )
        return np.array(fitness_scores)
    
    def tournament_selection(self, population, fitness_scores):
        """Tournament selection"""
        selected = []
        
        for _ in range(self.pop_size):
            competitors_idx = np.random.choice(len(population), TOURNAMENT_SIZE, replace=False)
            competitors_fitness = fitness_scores[competitors_idx]
            winner_idx = competitors_idx[competitors_fitness.argmax()]
            selected.append(population[winner_idx].copy())
        
        return np.array(selected)
    
    def two_point_crossover(self, parent1, parent2):
        """Two-point crossover"""
        if np.random.rand() > CROSSOVER_RATE:
            return parent1.copy(), parent2.copy()
        
        point1, point2 = sorted(np.random.choice(self.n_features, 2, replace=False))
        
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        child1[point1:point2] = parent2[point1:point2]
        child2[point1:point2] = parent1[point1:point2]
        
        return child1, child2
    
    def adaptive_mutate(self, chromosome):
        """Mutação adaptativa"""
        for i in range(len(chromosome)):
            if np.random.rand() < self.mutation_rate:
                chromosome[i] = 1 - chromosome[i]
        
        if chromosome.sum() == 0:
            chromosome[np.random.randint(0, self.n_features)] = 1
        
        return chromosome
    
    def apply_elitism(self, population, fitness_scores, new_population):
        """Elitismo com diversity preservation"""
        sorted_idx = np.argsort(fitness_scores)[::-1]
        elite = []
        seen = set()
        
        for idx in sorted_idx:
            chromo_tuple = tuple(population[idx])
            if chromo_tuple not in seen:
                elite.append(population[idx])
                seen.add(chromo_tuple)
            if len(elite) >= ELITISM_COUNT:
                break
        
        elite = np.array(elite)
        new_population[:len(elite)] = elite
        
        return new_population
    
    def run(self):
        """Executa o GA refinado"""
        population = self.initialize_population()
        
        for generation in tqdm(range(self.generations), desc="Gerações"):
            # 1. AVALIAÇÃO
            fitness_scores = self.evaluate_population_parallel(population)
            
            diversity = calculate_diversity(population)
            self.diversity_history.append(diversity)
            
            # Atualizar melhor
            best_idx = fitness_scores.argmax()
            current_best = fitness_scores[best_idx]
            
            if current_best > self.best_fitness:
                self.best_fitness = current_best
                self.best_chromosome = population[best_idx].copy()
                self.generations_without_improvement = 0
            else:
                self.generations_without_improvement += 1
            
            # Adaptive mutation
            if self.generations_without_improvement > 15:
                self.mutation_rate = min(MUTATION_RATE_MAX, self.mutation_rate * 1.15)
            else:
                self.mutation_rate = max(MUTATION_RATE_INITIAL, self.mutation_rate * 0.95)
            
            self.mutation_rate_history.append(self.mutation_rate)
            
            # Histórico
            self.best_fitness_history.append(fitness_scores.max())
            self.avg_fitness_history.append(fitness_scores.mean())
            self.n_features_history.append(population[best_idx].sum())
            
            # Early stopping
            if self.generations_without_improvement >= EARLY_STOP_PATIENCE:
                print(f"\n    Early stopping na geração {generation+1}")
                # Preencher histórico
                for _ in range(generation + 1, self.generations):
                    self.best_fitness_history.append(self.best_fitness_history[-1])
                    self.avg_fitness_history.append(self.avg_fitness_history[-1])
                    self.n_features_history.append(self.n_features_history[-1])
                    self.diversity_history.append(self.diversity_history[-1])
                    self.mutation_rate_history.append(self.mutation_rate_history[-1])
                break
            
            # 2. SELEÇÃO
            parents = self.tournament_selection(population, fitness_scores)
            
            # 3. CROSSOVER E MUTAÇÃO
            new_population = []
            for i in range(0, self.pop_size - 1, 2):
                child1, child2 = self.two_point_crossover(parents[i], parents[i+1])
                child1 = self.adaptive_mutate(child1)
                child2 = self.adaptive_mutate(child2)
                new_population.extend([child1, child2])
            
            if len(new_population) < self.pop_size:
                new_population.append(parents[-1])
            
            new_population = np.array(new_population[:self.pop_size])
            
            # 4. ELITISMO
            population = self.apply_elitism(population, fitness_scores, new_population)
        
        return self.best_chromosome, self.best_fitness

# ==================== BASELINE ====================
def evaluate_baseline(X_train, y_train, X_test, y_test):
    """Baseline com todas as features"""
    start = time.time()
    knn = KNeighborsClassifier()
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    elapsed = time.time() - start
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy, elapsed

# ==================== ENSEMBLE ====================
def create_ensemble(best_runs, X_train, y_train, X_test, y_test):
    """Cria ensemble dos melhores runs (selecionados por fitness de validação)"""
    print(f"\n[4] Criando ENSEMBLE dos top-{N_BEST_FOR_ENSEMBLE} runs...")
    
    classifiers = []
    for i, run in enumerate(best_runs[:N_BEST_FOR_ENSEMBLE]):
        selected_features = run['features']
        X_train_selected = X_train[:, selected_features]
        
        knn = KNeighborsClassifier()
        knn.fit(X_train_selected, y_train)
        
        classifiers.append((f'knn_{i}', knn, selected_features))
    
    # Voting Classifier
    voting_clf = VotingClassifier(
        estimators=[(name, clf) for name, clf, _ in classifiers],
        voting='hard'
    )
    
    # Wrapper customizado para respeitar features de cada modelo
    class EnsembleWrapper:
        def __init__(self, classifiers_with_features):
            self.classifiers = classifiers_with_features
        
        def predict(self, X):
            predictions = []
            for name, clf, features in self.classifiers:
                X_selected = X[:, features]
                pred = clf.predict(X_selected)
                predictions.append(pred)
            
            predictions = np.array(predictions)
            final_pred = np.apply_along_axis(
                lambda x: np.bincount(x).argmax(), 
                axis=0, 
                arr=predictions
            )
            return final_pred
    
    ensemble = EnsembleWrapper(classifiers)
    y_pred_ensemble = ensemble.predict(X_test)
    ensemble_accuracy = accuracy_score(y_test, y_pred_ensemble)
    
    print(f"    Ensemble Acurácia: {ensemble_accuracy:.4f} ({ensemble_accuracy*100:.2f}%)")
    
    return ensemble_accuracy

# ==================== EXECUÇÃO PRINCIPAL ====================
def main():
    print("="*70)
    print(f" Config: Pop={POPULATION_SIZE}, Gen={GENERATIONS}, Runs={N_RUNS}")
    print(f" Técnicas: Fitness=validação, Regularização={FEATURE_PENALTY}")
    print(f" Ensemble: {USE_ENSEMBLE} (Top-{N_BEST_FOR_ENSEMBLE})")
    print("="*70)
    
    # Carregar dados
    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_and_split_data()
    n_features = X_train.shape[1]
    
    # ==================== BASELINE ====================
    print("\n[1] Avaliando BASELINE (todas as features)...")
    baseline_acc, baseline_time = evaluate_baseline(X_train, y_train, X_test, y_test)
    print(f"    Acurácia: {baseline_acc:.4f} ({baseline_acc*100:.2f}%) | Tempo: {baseline_time:.2f}s")
    
    # ==================== GA ====================
    print(f"\n[2] Executando GA REFINADO ({N_RUNS} runs)...")
    all_results = []
    all_histories = []
    
    for run in range(N_RUNS):
        np.random.seed(RANDOM_STATE + run)  # garante aleatoriedade entre runs

        print(f"\n    RUN {run+1}/{N_RUNS}")
        start = time.time()
        
        ga = GeneticAlgorithmRefined(
            n_features=n_features,
            pop_size=POPULATION_SIZE,
            generations=GENERATIONS,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val
        )  
        
        best_chromosome, best_fitness = ga.run()
        elapsed = time.time() - start
        
        # Testar no conjunto de TESTE
        selected_features = np.where(best_chromosome == 1)[0]
        X_train_selected = X_train[:, selected_features]
        X_test_selected = X_test[:, selected_features]
        
        knn = KNeighborsClassifier()
        knn.fit(X_train_selected, y_train)
        y_pred = knn.predict(X_test_selected)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        all_results.append({
            'n_features': len(selected_features),
            'test_accuracy': test_accuracy,
            'fitness': best_fitness,          # fitness de validação (com penalização)
            'time': elapsed,
            'features': selected_features,
            'chromosome': best_chromosome
        })
        
        all_histories.append({
            'best': ga.best_fitness_history,
            'avg': ga.avg_fitness_history,
            'n_features': ga.n_features_history,
            'diversity': ga.diversity_history,
            'mutation_rate': ga.mutation_rate_history
        })
        
        print(f"    Features: {len(selected_features)}/{n_features} | "
              f"Fitness: {best_fitness:.4f} | "
              f"Acurácia Teste: {test_accuracy:.4f} | "
              f"Tempo: {elapsed:.2f}s")
    
    # ==================== ENSEMBLE ====================
    # Ordenar pelos melhores fitness de validação (não por acurácia de teste!)
    all_results_sorted = sorted(all_results, key=lambda x: x['fitness'], reverse=True)
    
    ensemble_acc = None
    if USE_ENSEMBLE:
        ensemble_acc = create_ensemble(all_results_sorted, X_train, y_train, X_test, y_test)
    
    # ==================== RESULTADOS ====================
    print("\n" + "="*70)
    print("RESULTADOS FINAIS")
    print("="*70)
    
    avg_n_features = np.mean([r['n_features'] for r in all_results])
    std_n_features = np.std([r['n_features'] for r in all_results])
    avg_test_acc = np.mean([r['test_accuracy'] for r in all_results])
    std_test_acc = np.std([r['test_accuracy'] for r in all_results])
    avg_time = np.mean([r['time'] for r in all_results])
    
    print("\n TABELA COMPARATIVA:")
    print("-" * 90)
    print(f"{'Método':<35} {'# Features':<20} {'Acurácia Teste (%)':<25} {'Tempo (s)':<10}")
    print("-" * 90)
    print(f"{'Baseline (sem seleção)':<35} {f'{n_features}':<20} "
          f"{f'{baseline_acc*100:.2f}':<25} {f'{baseline_time:.2f}':<10}")
    print(f"{'GA Refinado (média ± std)':<35} {f'{avg_n_features:.1f} ± {std_n_features:.1f}':<20} "
          f"{f'{avg_test_acc*100:.2f} ± {std_test_acc*100:.2f}':<25} {f'{avg_time:.2f}':<10}")
    
    if USE_ENSEMBLE and ensemble_acc is not None:
        print(f"{'GA + Ensemble (top-3)':<35} {'-':<20} "
              f"{f'{ensemble_acc*100:.2f}':<25} {'-':<10}")
    print("-" * 90)
    
    # Melhor e pior run (por acurácia de teste)
    best_run = max(all_results, key=lambda x: x['test_accuracy'])
    worst_run = min(all_results, key=lambda x: x['test_accuracy'])
    
    print(f"\n MELHOR RUN:")
    print(f"    Features: {best_run['n_features']}/{n_features} "
          f"({best_run['n_features']/n_features*100:.1f}% do total)")
    print(f"    Acurácia: {best_run['test_accuracy']:.4f} ({best_run['test_accuracy']*100:.2f}%)")
    print(f"    Ganho: {(best_run['test_accuracy']-baseline_acc)*100:+.2f}%")
    print(f"    Features: {[feature_names[i] for i in best_run['features']]}")
    
    print(f"\n PIOR RUN:")
    print(f"    Features: {worst_run['n_features']}/{n_features}")
    print(f"    Acurácia: {worst_run['test_accuracy']:.4f} ({worst_run['test_accuracy']*100:.2f}%)")
    
    improvement = (avg_test_acc - baseline_acc) * 100
    reduction = (1 - avg_n_features / n_features) * 100
    
    print(f"\n ESTATÍSTICAS:")
    print(f"    Melhoria média: {improvement:+.2f}%")
    print(f"    Redução dimensional: -{reduction:.1f}%")
    print(f"    Consistência (std): ±{std_test_acc*100:.2f}%")
    
    if USE_ENSEMBLE and ensemble_acc is not None:
        ensemble_improvement = (ensemble_acc - baseline_acc) * 100
        print(f"    Ensemble vs Baseline: {ensemble_improvement:+.2f}%")
    
    # ==================== GRÁFICOS ====================
    print("\n[3] Gerando gráficos...")
    
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    fig.suptitle('GA Refined - Feature Selection with Regularization', 
                 fontsize=18, fontweight='bold')
    
    # Gráfico 1: Fitness
    ax1 = fig.add_subplot(gs[0, :2])
    avg_best = np.mean([h['best'] for h in all_histories], axis=0)
    std_best = np.std([h['best'] for h in all_histories], axis=0)
    avg_avg = np.mean([h['avg'] for h in all_histories], axis=0)
    
    ax1.plot(avg_best, label='Best Fitness', linewidth=2.5, color='#2ecc71')
    ax1.fill_between(range(len(avg_best)), avg_best-std_best, avg_best+std_best, 
                      alpha=0.2, color='#2ecc71')
    ax1.plot(avg_avg, label='Avg Fitness', linewidth=2, color='#3498db', alpha=0.7)
    ax1.axhline(y=baseline_acc, color='red', linestyle='--', 
                label=f'Baseline Test ({baseline_acc:.3f})', linewidth=2)
    ax1.set_xlabel('Geração', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Fitness (Val Score)', fontsize=12, fontweight='bold')
    ax1.set_title('Evolução do Fitness (Validação)', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Gráfico 2: Features
    ax2 = fig.add_subplot(gs[0, 2])
    avg_nfeat = np.mean([h['n_features'] for h in all_histories], axis=0)
    ax2.plot(avg_nfeat, linewidth=2.5, color='#e74c3c')
    ax2.axhline(y=n_features, color='gray', linestyle='--', label='Total', linewidth=2)
    ax2.axhline(y=avg_n_features, color='blue', linestyle=':', 
                label=f'Média ({avg_n_features:.1f})', linewidth=2)
    ax2.set_xlabel('Geração', fontsize=11, fontweight='bold')
    ax2.set_ylabel('# Features', fontsize=11, fontweight='bold')
    ax2.set_title('Redução Dimensional', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # Gráfico 3: Diversidade
    ax3 = fig.add_subplot(gs[1, 0])
    avg_div = np.mean([h['diversity'] for h in all_histories], axis=0)
    ax3.plot(avg_div, linewidth=2.5, color='#9b59b6')
    ax3.set_xlabel('Geração', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Diversidade', fontsize=11, fontweight='bold')
    ax3.set_title('Diversidade Genética', fontsize=13, fontweight='bold')
    ax3.set_ylim([0, 1])
    ax3.grid(True, alpha=0.3)
    
    # Gráfico 4: Mutation
    ax4 = fig.add_subplot(gs[1, 1])
    avg_mut = np.mean([h['mutation_rate'] for h in all_histories], axis=0)
    ax4.plot(avg_mut, linewidth=2.5, color='#e67e22')
    ax4.axhline(y=MUTATION_RATE_INITIAL, color='green', linestyle='--', 
                label='Inicial', linewidth=1.5)
    ax4.set_xlabel('Geração', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Mutation Rate', fontsize=11, fontweight='bold')
    ax4.set_title('Adaptive Mutation', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # Gráfico 5: Convergência
    ax5 = fig.add_subplot(gs[1, 2])
    std_conv = np.std([h['best'] for h in all_histories], axis=0)
    ax5.plot(std_conv, linewidth=2.5, color='#16a085')
    ax5.set_xlabel('Geração', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Std Dev', fontsize=11, fontweight='bold')
    ax5.set_title('Convergência', fontsize=13, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # Gráfico 6: Distribuição
    ax6 = fig.add_subplot(gs[2, 0])
    test_accs = [r['test_accuracy'] for r in all_results]
    ax6.hist(test_accs, bins=12, color='#1abc9c', alpha=0.7, edgecolor='black')
    ax6.axvline(x=baseline_acc, color='red', linestyle='--', label='Baseline', linewidth=2)
    ax6.axvline(x=avg_test_acc, color='blue', linestyle='-', label='GA Média', linewidth=2.5)
    if USE_ENSEMBLE and ensemble_acc is not None:
        ax6.axvline(x=ensemble_acc, color='purple', linestyle='-', 
                    label='Ensemble', linewidth=2.5)
    ax6.set_xlabel('Acurácia Teste', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Frequência', fontsize=11, fontweight='bold')
    ax6.set_title('Distribuição de Resultados', fontsize=13, fontweight='bold')
    ax6.legend(fontsize=9)
    ax6.grid(True, alpha=0.3, axis='y')
    
    # Gráfico 7: Trade-off
    ax7 = fig.add_subplot(gs[2, 1])
    nfeats = [r['n_features'] for r in all_results]
    accs = [r['test_accuracy'] for r in all_results]
    ax7.scatter(nfeats, accs, s=100, alpha=0.6, color='#3498db', edgecolors='black')
    ax7.axhline(y=baseline_acc, color='red', linestyle='--', linewidth=2, alpha=0.5)
    ax7.set_xlabel('# Features', fontsize=11, fontweight='bold')
    ax7.set_ylabel('Acurácia Teste', fontsize=11, fontweight='bold')
    ax7.set_title('Trade-off: Features vs Performance', fontsize=13, fontweight='bold')
    ax7.grid(True, alpha=0.3)
    
    # Gráfico 8: Box Plot
    ax8 = fig.add_subplot(gs[2, 2])
    data_to_plot = [[baseline_acc]*N_RUNS, test_accs]
    labels = ['Baseline', 'GA']
    
    if USE_ENSEMBLE and ensemble_acc is not None:
        data_to_plot.append([ensemble_acc]*N_RUNS)
        labels.append('Ensemble')
    
    bp = ax8.boxplot(data_to_plot, labels=labels, patch_artist=True,
                     showmeans=True, meanline=True)
    
    colors = ['#e74c3c', '#2ecc71', '#9b59b6']
    for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    ax8.set_ylabel('Acurácia', fontsize=11, fontweight='bold')
    ax8.set_title('Comparação Estatística', fontsize=13, fontweight='bold')
    ax8.grid(True, alpha=0.3, axis='y')
    
    plt.savefig('ga_refined_results.png', dpi=300, bbox_inches='tight')
    print("    Gráficos salvos: ga_refined_results.png")
    plt.show()
    
    print("\nExecução completa! GA Refinado com Regularização + Ensemble!")
    
    # ==================== ANÁLISE FINAL ====================
    print("\n" + "="*70)
    print(" ANÁLISE FINAL")
    print("="*70)
    
    if avg_test_acc > baseline_acc:
        print(f"GA VENCEU: +{improvement:.2f}% com {reduction:.1f}% menos features")
    elif abs(improvement) < 0.5:
        print(f"EMPATE: {improvement:+.2f}% com {reduction:.1f}% menos features")
        print("   → Trade-off aceitável: menos features, mesma performance")
    else:
        print(f"Baseline melhor: {improvement:+.2f}%")
    
    if USE_ENSEMBLE and ensemble_acc is not None and ensemble_acc > baseline_acc:
        ensemble_improvement = (ensemble_acc - baseline_acc) * 100
        print(f"\nENSEMBLE É O CAMPEÃO: +{ensemble_improvement:.2f}% vs baseline")
    
    print("\nINSIGHTS:")
    print(f"   • Features mais selecionadas: ", end="")
    
    # Contar features mais frequentes
    feature_counts = np.zeros(n_features)
    for result in all_results:
        for feat_idx in result['features']:
            feature_counts[feat_idx] += 1
    
    top_features_idx = np.argsort(feature_counts)[-5:][::-1]
    for idx in top_features_idx:
        print(f"{feature_names[idx]} ({int(feature_counts[idx])}/{N_RUNS}), ", end="")
    
    print(f"\n   • Redução média: {n_features} → {avg_n_features:.1f} features")
    print(f"   • Consistência: {std_test_acc*100:.2f}% (quanto menor, melhor)")
    print(f"   • Tempo médio: {avg_time:.2f}s por run")

if __name__ == "__main__":
    main()
