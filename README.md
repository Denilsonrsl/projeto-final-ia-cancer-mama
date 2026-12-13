# Diagnóstico de Câncer de Mama com Aprendizagem de Máquina

Projeto Final da disciplina de **Inteligência Artificial** (ADS – IFPB).

**Autor:** Denilson Rodrigues

## Sobre o projeto

Classificação binária de tumores de mama (**benigno** ou **maligno**) a partir de 30 atributos numéricos extraídos de imagens de punção aspirativa por agulha fina. O objetivo é comparar cinco classificadores sob o mesmo protocolo de avaliação:

- Regressão Logística
- KNN (k = 5)
- SVM (kernel RBF)
- Random Forest (200 árvores)
- Rede Neural MLP (camadas ocultas de 32 e 16 neurônios)

**Esfera de IA:** Aprendizagem de Máquina (com Rede Neural no conjunto de modelos).

## Dados

Breast Cancer Wisconsin (Diagnostic), já incluído na biblioteca scikit-learn (não precisa baixar nada):

- 569 instâncias (357 benignas e 212 malignas)
- 30 atributos numéricos
- Sem valores ausentes

## Metodologia

- Divisão estratificada: 80% treino (455) e 20% teste (114), semente aleatória 42
- Padronização dos atributos (`StandardScaler`) dentro de um *pipeline* para os modelos que precisam
- Validação cruzada estratificada de 10 *folds* no conjunto de treino
- Avaliação final no conjunto de teste com acurácia, precisão, revocação e F1 (classe positiva = benigno)

## Resultados

| Modelo | Acurácia CV (± dp) | Acurácia (teste) | F1 (teste) |
|---|---|---|---|
| Regressão Logística | 98,24 ± 1,33 | 98,25 | 98,61 |
| KNN (k = 5) | 96,71 ± 1,48 | 95,61 | 96,55 |
| SVM (RBF) | 97,37 ± 1,31 | 98,25 | 98,61 |
| Random Forest | 96,28 ± 3,37 | 95,61 | 96,55 |
| Rede Neural (MLP) | 99,13 ± 1,07 | 95,61 | 96,45 |

Valores em %. Resultados completos em `resultados_cv.csv` e `resultados_teste.csv`.

![Acurácia no teste](fig_acuracia.png)
![Matriz de confusão](fig_confusao.png)
![Importância dos atributos](fig_importancia.png)

**Limitações:** conjunto pequeno, uma única partição treino/teste e hiperparâmetros não otimizados. As diferenças de uma ou duas instâncias entre os modelos não são estatisticamente conclusivas. Este projeto é didático e **não substitui avaliação médica**.

## Como executar

Opção 1, no Google Colab: abra o arquivo `diagnostico_cancer_mama.ipynb` e execute todas as células.

Opção 2, no computador:

```bash
pip install scikit-learn pandas matplotlib
python diagnostico_cancer_mama.py
```

## Arquivos

| Arquivo | Descrição |
|---|---|
| `diagnostico_cancer_mama.ipynb` | Notebook com o experimento |
| `diagnostico_cancer_mama.py` | Mesmo experimento em script Python |
| `resultados_cv.csv` | Resultados da validação cruzada |
| `resultados_teste.csv` | Resultados no conjunto de teste |
| `fig_*.png` | Figuras usadas no artigo |
| `Artigo_Projeto_Final_IA.docx` | Artigo no modelo do SIMPIF |

## Uso de LLMs

O Claude (Anthropic) foi utilizado como apoio na estruturação do código e na revisão do texto, conforme incentivado pela atividade.
