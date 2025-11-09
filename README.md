# TDE 3: Seleção de Atributos com Algoritmo Genético (Breast Cancer)

Projeto acadêmico para a disciplina de Inteligência Artificial com o objetivo de implementar um Algoritmo Genético (GA) para otimizar a seleção de atributos (*feature selection*).

O algoritmo busca encontrar um subconjunto de *features* do dataset *Breast Cancer* que maximize a acurácia de um classificador K-Nearest Neighbors (KNN), ao mesmo tempo que reduz a dimensionalidade do problema.

## 🚀 Metodologia e Técnicas

O script `TDE3.py` implementa uma solução de *wrapper-based feature selection*, onde a função de fitness avalia diretamente o desempenho do classificador.

* **Representação:** Vetor binário de 30 posições (uma para cada *feature* do dataset). `1` indica que a *feature* foi selecionada, `0` que foi descartada.
* **Fitness:** Acurácia no conjunto de validação (20% dos dados), com uma leve penalização por número de *features* para incentivar a parcimônia (modelos menores).
* **Seleção:** *Tournament Selection* (tamanho 5).
* **Crossover:** *Two-Point Crossover* (taxa de 85%).
* **Mutação:** **Mutação Adaptativa**, que aumenta dinamicamente a taxa de 3% para até 12% quando o algoritmo estagna, ajudando a escapar de ótimos locais.
* **Elitismo:** Preservação dos 25 melhores indivíduos únicos (*diversity preservation*) para garantir que as melhores soluções avancem sem saturar a população.
* **Inicialização:** População "inteligente" com bias para menos *features* (40% com 5-10 *features*) para acelerar a busca por parcimônia.
* **Otimização:** Avaliação de fitness paralelizada com `joblib` para usar todos os cores da CPU.
* **Robustez:** O script executa 20 *runs* independentes para analisar a estabilidade e a variância estatística da solução encontrada.

## 🏁 Como Executar

1.  Clone o repositório.
2.  Certifique-se de ter as bibliotecas Python necessárias instaladas:
    ```bash
    pip install numpy matplotlib seaborn scikit-learn tqdm joblib
    ```
3.  Execute o script principal:
    ```bash
    python TDE3.py
    ```
4.  Ao final da execução, o script irá:
    * Imprimir a tabela de resultados comparativos no console[cite: 194, 195].
    * Gerar o gráfico `ga_refined_results.png` com a análise consolidada das execuções.
    * Salvar o `Log.txt` com o output detalhado de cada um dos 20 *runs*.

## 📊 Resultados

A análise dos 20 *runs* independentes mostrou que o GA é extremamente eficaz em reduzir a dimensionalidade, mas apresentou alta variabilidade nos resultados de acurácia. Em média, o GA foi inferior ao *baseline*, mas o **melhor *run*** individual conseguiu superar o *baseline* usando 80% menos *features*.

A tentativa de usar um *Ensemble* com os 3 melhores modelos (baseado no fitness de validação) teve um desempenho significativamente pior (84.21%), indicando *overfitting* ao conjunto de validação[cite: 90, 97].

### Tabela Comparativa (Média de 20 Execuções)

| Método | # Features | Accuracy Test Set (%) | Tempo (s) |
| :--- | :--- | :--- | :--- |
| Without Selection | 30 | 92.98% | 1.52 |
| GA (média ± desvio) | 4.3 ± 1.9 | 90.04% ± 3.82% | 4.51 |
| GA + Ensemble (Top-3) | - | 84.21% | - |

### Melhor Run (Individual)

O melhor *run* individual alcançou **93.86%** de acurácia no conjunto de teste (superando o *baseline* em +0.88%) usando apenas **6 *features***:
* `mean texture` [cite: 102]
* `radius error` [cite: 103]
* `texture error` [cite: 104]
* `perimeter error` [cite: 105]
* `worst radius` [cite: 106]
* `worst perimeter` [cite: 107]

## 📈 Visualização dos Resultados

O gráfico abaixo consolida a média e o desvio padrão de todas as 20 execuções do algoritmo, mostrando a evolução do fitness, a rápida redução dimensional e a resposta da mutação adaptativa à queda de diversidade.

![Resultados do Algoritmo Genético](ga_refined_results.png)