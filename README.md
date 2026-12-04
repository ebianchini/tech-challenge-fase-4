# Credit Scoring: Sustentacao e Confiabilidade

Projeto de demonstracao tecnica para contratos de dados, simulacao e deteccao de drift,
observabilidade operacional e governanca de um classificador de risco de credito. O score nao deve
ser usado para aprovar ou recusar credito.

## Estado da implementacao

A Etapa 1 valida o CSV com Pandera, treina e avalia os modelos Dummy e regressão logística e
publica os artefatos exploratórios no MLflow Tracking. A DAG batch também executa os cenários
sintéticos e gera relatórios Evidently. A API oferece health checks e métricas operacionais.

O CSV esta em `data/raw/loan_dataset_20000.csv`; segundo informacao do responsavel pelo projeto, a
origem e o Kaggle. A pagina/autoria exata, licenca, representatividade e permissao de uso ainda nao
foram verificadas. A origem informada nao constitui comprovacao de licenca ou autorizacao; limitar
o uso a demonstracao controlada ate a verificacao e aprovacao apropriadas. O dataset e versionado
com DVC, nao como conteudo Git. Nenhum remote DVC foi configurado porque o destino AWS e as
credenciais ainda dependem de decisao.

A imagem Docker da API foi construida e smoke-testada; os servicos Compose iniciaram e seus
endpoints de saude responderam com sucesso. A readiness da API retorna 503 enquanto nao houver
modelo carregado, conforme esperado nesta fase.

## Requisitos locais

- Python 3.12 e [uv](https://docs.astral.sh/uv/)
- [just](https://just.systems/)
- Docker Desktop com Linux containers para os servicos Compose

## Preparacao

```powershell
uv sync --locked --all-groups
Copy-Item .env.example .env
```

Edite `.env` e substitua `GRAFANA_ADMIN_PASSWORD` por uma senha local antes de iniciar os
servicos. O arquivo `.env` e ignorado pelo Git.

## Comandos

`just` lista as receitas disponiveis. Comandos principais:

```powershell
just test
just lint
just lock-check
just api
just services-up
just services-status
just services-down
```

### Etapa 1 — Validação, treino e avaliação

```powershell
just validate-data
just dvc-repro
```

`just validate-data` grava o resultado do contrato e o perfil agregado em `reports/stage1/`.
`just dvc-repro` executa validação, split, treino, avaliação e publicação com os estágios do
`dvc.yaml`. `just train` executa o mesmo fluxo diretamente. A fonte padrão precisa corresponder
ao hash registrado no ponteiro DVC. Use `--source` e `--output` para executar com outra fonte e
em outro diretório. O manifesto identifica entradas alternativas explicitamente.

```powershell
uv run --group training credit-risk train --source tests/fixtures/loans_invalid.csv
```

O fixture acima produz `INVALID_DATA_CONTRACT`, código de saída 2 e contagens por regra. O
contrato exige as 22 colunas, tipos compatíveis, valores obrigatórios e finitos, `age > 18`,
domínios categóricos da fonte, alvo binário e limites estruturais para quantidades, prazos e
valores de empréstimo. O perfil registra divergências acima de 0,12 entre `annual_income` e
`monthly_income × 12` e casos de `current_balance > total_credit_limit` para revisão. Essas duas
checagens são descritivas enquanto se confirma o significado de cada campo. O SDD mantém a
identificação de duplicatas por igualdade de todos os campos. A chave de pessoa ou solicitação
continua pendente para piloto ou produção.

O split estratificado de 70/15/15 tem seed configurada em `params.json`. `splits.json` guarda
posições, contagens e a identidade da fonte. O treino é a referência e ajusta o escalonamento, a
codificação one-hot e os classificadores. O codificador trata novos valores categóricos no
scoring batch com `handle_unknown="ignore"`. O teste é o holdout.

`evaluation.json` contém PR-AUC trapezoidal e Average Precision, ROC-AUC, precision, recall, F1,
matriz de confusão, Brier score, log loss e pontos da curva de calibração. A classe positiva das
métricas é `loan_paid_back=0` e o limiar 0,5 é usado para diagnóstico offline. A ausência de datas
limita a avaliação a partições aleatórias. O Model Registry fica sujeito aos gates e às aprovações
previstos no SDD.

### Disponibilidade temporal das features

| Campos | Quando precisariam estar disponíveis | Uso no baseline |
| --- | --- | --- |
| `annual_income`, `monthly_income`, `employment_status`, `loan_purpose`, `loan_amount` | Declaração e valor solicitado na entrada do pedido | Incluídos provisoriamente para a demonstração |
| `loan_term` | Prazo solicitado na entrada do pedido | Incluído provisoriamente, sujeito à confirmação de que representa o pedido |
| `debt_to_income_ratio`, `credit_score`, `num_of_open_accounts`, `total_credit_limit`, `delinquency_history`, `public_records`, `num_of_delinquencies` | Consulta ou cálculo com dados conhecidos até a solicitação | Incluídos provisoriamente para a demonstração |
| `current_balance` | Saldo aferido na solicitação, excluindo o empréstimo avaliado | Excluído até confirmar a origem e o instante de captura |
| `grade_subgrade`, `interest_rate`, `installment` | Possível geração na precificação ou na decisão | Excluídos pelo risco de vazamento |
| `age`, `gender`, `marital_status`, `education_level` | Atributos da pessoa, disponíveis em princípio no cadastro | Excluídos. Auditoria de equidade depende de aprovação e acesso restrito |
| `loan_paid_back` | Resultado conhecido após o período de pagamento | Alvo do treino e da avaliação |

A fonte carece de timestamps e metadados sobre a ordem de produção dos atributos. A disponibilidade
indicada é uma hipótese a validar antes de qualquer uso fora da demonstração.

### MLflow e Airflow

O tracking local usa `.mlflow/tracking.db` e `.mlflow/artifacts` por padrão. Para abrir o resultado,
execute `uv run --group training mlflow ui --backend-store-uri sqlite:///.mlflow/tracking.db`.
Para publicar no MLflow do Compose a partir do host, configure a variável abaixo antes do treino.

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
```

`publication.json` associa a avaliação, a linhagem e os fingerprints dos modelos ao ID do run.
`fit/pipelines.zip` contém os dois pipelines serializados, identificados pelos hashes de
`fit/models.json`. Use os pipelines serializados apenas a partir do diretório de artefatos
confiável do projeto.

A DAG `credit_risk_pipeline` é manual. Inicie os serviços com o comando abaixo e dispare a DAG na
interface do Airflow.

```powershell
docker compose up -d --build mlflow airflow
```

O runtime de tarefas fica em um ambiente uv separado do runtime Airflow. A DAG valida antes de
perfilar, dividir, treinar e avaliar. As simulações independentes usam o holdout e produzem
predições agregadas, testes e relatórios HTML.
A publicação ocorre ao final no MLflow. Cada tarefa usa o diretório de artefatos da execução e
avança somente com sucesso das dependências.

Para executar simulação e detecção manualmente após o treino, use `just simulate-drift` e
`just detect-drift`. `just report-drift` regenera os relatórios para cenários já pontuados.

Interfaces locais:

- Grafana: http://localhost:3000
- MLflow: http://localhost:5000
- Airflow: http://localhost:8080
- Prometheus: http://localhost:9090
- Loki: http://localhost:3100

O usuario/senha temporarios do Airflow standalone sao gerados pelo servico; consulte
`docker compose logs airflow`. As portas publicadas estao limitadas a `127.0.0.1`.

No Linux, cAdvisor pode ser iniciado com `just services-up-linux-metrics`. Docker Desktop no
Windows pode nao expor ao cAdvisor os metadados do host Linux da mesma forma; validar essa
integracao antes de depender das metricas de infraestrutura. Se metricas do host Windows forem
necessarias, usar o `windows_exporter` aprovado para o ambiente.

## Observabilidade local

Os comandos manuais executam no host. O Compose inicia os serviços de apoio e a DAG é disparada
manualmente no Airflow.

Prometheus coleta por scrape direto a API em `host.docker.internal:8000/metrics` e o futuro exporter
batch em `host.docker.internal:9100/metrics`. A API inicial retorna readiness indisponivel ate que
um modelo validado seja implementado e carregado. A receita `just api` escuta em `0.0.0.0` para
permitir o scrape pelo Docker; use-a somente em rede de desenvolvimento confiavel e mantenha as
regras de firewall do host restritivas.

## Dados e reproducibilidade

Use `just dvc-status` para verificar o estado local dos dados. Se o CSV original estiver fora do
workspace, copie-o para `data/raw/loan_dataset_20000.csv` e confira o MD5
`8e59d5aab11b1bdd63d603c49bf3d557`. Reponha o objeto no cache local com o comando abaixo.

```powershell
uv run --group training dvc commit data/raw/loan_dataset_20000.csv.dvc
```

O destino remoto, os acessos e a retenção dependem da decisão de armazenamento AWS. Mantenha
dados, credenciais e `.env` fora do Git.

## Governanca

O plano de governanca, privacidade LGPD, retencao, base legal e limites da analise causal sera
consolidado nesta documentacao na etapa 4, sem presumir decisoes juridicas ou causais.
