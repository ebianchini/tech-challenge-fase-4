# Credit Scoring: Sustentacao e Confiabilidade

Projeto de demonstracao tecnica para contratos de dados, simulacao e deteccao de drift,
observabilidade operacional e governanca de um classificador de risco de credito. O score nao deve
ser usado para aprovar ou recusar credito.

## Estado da implementacao

A Etapa 1 valida o CSV com Pandera, treina e avalia os modelos Dummy e regressão logística e
publica os artefatos exploratórios no MLflow Tracking. A Etapa 2 simula Data Drift e Concept Drift
em cenários separados, compara as distribuições e gera relatórios Evidently. A Etapa 3 reúne
métricas da API e dos jobs batch no Prometheus, logs sanitizados no Loki e painéis no Grafana.
A Etapa 4 documenta o tratamento de dados, os controles de privacidade e as hipóteses causais
do protótipo.

O CSV `data/raw/loan_dataset_20000.csv` corresponde ao arquivo de mesmo nome da versao 2 da pagina
Kaggle [Loan Prediction Dataset 2025](https://www.kaggle.com/datasets/nabihazahid/loan-prediction-dataset-2025/data),
publicada por Nabiha Zahid. O metadata da versao descreve o conjunto como sintetico e declara a
licenca Apache 2.0. O arquivo baixado dessa versao e o arquivo local tem tamanho de 2.611.038 bytes
e SHA-256 identico: `8a9579d43c4fd310a1260c0e7955bf3562d6983285de79da196189271f95da77`.
Essa correspondencia comprova a identidade da copia verificada, nao a representatividade do
dataset nem sua adequacao para decisao real de credito. Preserve atribuicao e termos da licenca
Apache 2.0 ao redistribuir o dataset ou derivados. O CSV e versionado com DVC, nao como conteudo Git.

A API oferece scoring em lote pelo baseline ONNX, health checks e métricas operacionais. Sem um
artefato ONNX configurado e validado, readiness retorna 503 e scoring é bloqueado. O score é
exploratório e não aprova nem recusa crédito.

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
uv run --group training dvc repro publish
```

`just validate-data` grava o resultado do contrato e o perfil agregado em `reports/stage1/`.
`dvc repro publish` executa validação, split, treino, avaliação e publicação do baseline com os
estágios do `dvc.yaml`. `just train` executa o mesmo fluxo diretamente. A fonte padrão precisa corresponder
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

O estágio `fit` também exporta o pipeline logístico para `fit/onnx/`, com nome imutável baseado no
SHA-256 e `manifest.json`. O gate compara probabilidades com tolerância absoluta máxima de `1e-5`
e exige igualdade exata das classes, incluindo exemplos com categorias não vistas. A tolerância e
o resultado da equivalência ficam versionados nos parâmetros e no manifesto; uma falha impede a
publicação downstream.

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

`publication.json` associa a avaliação, a linhagem e os fingerprints dos modelos e do split ao ID
do run. A avaliação e a publicação conferem o hash das posições do split usado no treino.
`fit/pipelines.zip` contém os dois pipelines serializados, identificados pelos hashes de
`fit/models.json`. Use os pipelines serializados apenas a partir do diretório de artefatos
confiável do projeto. O run também publica o modelo ONNX e seu manifesto de compatibilidade.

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

### Etapa 2 — Simulação e detecção de drift

Execute as duas etapas com `just dvc-repro`. O DVC acompanha a validação, o treino, cada simulação,
a avaliação dos snapshots, os relatórios e a publicação. Após treinar o baseline, é possível
executar somente a Etapa 2 sem usar o DVC para orquestração.

```powershell
just simulate-drift
just detect-drift
just publish-drift
```

`just report-drift` usa os cenários já avaliados para gerar novamente os relatórios. O CLI aceita
`--drift-config` para executar uma configuração alternativa. Com `--output` personalizado ou em
uma execução da DAG, os artefatos ficam no subdiretório `drift` da execução.

| Cenário | T0 | T1 | T2 |
| --- | --- | --- | --- |
| Data Drift | Holdout intacto | Rendas +2,5% e desemprego +2,5 p.p. | Rendas +5% e desemprego +5 p.p. |
| Concept Drift | Holdout intacto | Inadimplência +5 p.p. | Inadimplência +10 p.p. |

No Data Drift, somente linhas originalmente `Employed` podem ser reclassificadas como
`Unemployed`. No Concept Drift, somente rótulos originalmente pagos podem mudar, com todos os
preditores preservados. T1 é subconjunto de T2 em cada cenário. `drift.json` registra a seed e as
intensidades em pontos-base. Se as proporções exigirem uma fração de linha ou ultrapassarem o
grupo elegível, o estágio falha com a causa explícita.

Os manifestos `reports/drift/{data,concept}/manifests/T*.json` registram a linhagem da fonte, a
versão do código, o split, o schema, as posições selecionadas e as distribuições dos preditores
do baseline e do alvo antes e depois da transformação. Os hashes permitem conferir o holdout,
cada snapshot e a invariância das features no Concept Drift. A pontuação por linha é calculada
em memória. `scores.json` persiste os histogramas e as métricas agregadas.

Em cada cenário, `tests.json` contém as comparações de T0, T1 e T2 com o treino e o próprio T0.
Os oito HTML em `reports/drift/{data,concept}/html/` mostram T1 e T2 contra cada referência,
incluindo as distribuições Evidently, os sinais estatísticos e a tendência T0–T1–T2 de renda,
emprego, prevalência, escores e métricas de classificação. O Concept Drift identifica os
rótulos alterados em T1 e T2 como sintéticos. A geração dos HTML é reproduzível com os mesmos
dados, parâmetros, código e dependências. Cada HTML identifica a fonte, o split e o modelo.
`reports/drift/publication.json` registra os hashes e o caminho dos artefatos publicados no mesmo
run MLflow do baseline.

Para as features numéricas, o PSI usa decis da referência, limites externos abertos e suavização
de 0,5 por faixa. Uma referência constante usa três faixas, abaixo, igual e acima de seu valor.
O KS assintótico compara treino e holdout, com resultados aproximados em
colunas com empates. As categorias usam qui-quadrado com V de Cramér quando as frequências
esperadas permitem. Contra T0, permutações dentro dos pares usam KS para numéricas e variação
total para categorias. O ajuste de Holm é aplicado aos testes disponíveis em cada combinação
de cenário, período e referência, com α exploratório de 0,05. As simulações são controladas e
os resultados medem o efeito do experimento sobre a amostra disponível.
[Documentação do KS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html) ·
[Testes por permutação](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) ·
[Correções para comparações múltiplas](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html)

Para esta demonstracao sintetica, `drift.json` usa limites provisórios de revisao: PSI mínimo `0.10`,
p-valor ajustado máximo `0.05` após Holm e queda absoluta mínima de PR-AUC `0.05`. Eles geram
sinais para análise dos cenários, não decisões automáticas nem limites aprovados para produção.
Rever os valores contra os resultados T0/T1/T2 e manter aprovação de Crédito/Risco pendente para
qualquer uso real.
Na execução atual, o relatório Data Drift de T2 mostra p ajustado de Holm de aproximadamente
`0.0089` para renda, mas PSI de `0.0115`, abaixo do corte didático `0.10`. Portanto, o teste
estatístico evidencia a mudança, enquanto o sinal operacional provisório não marca renda; os
relatórios devem ser interpretados em conjunto, sem tratar esse corte como verdade universal.

Interfaces locais:

- Grafana: http://localhost:3000
- MLflow: http://localhost:5000
- Airflow: http://localhost:8080
- Prometheus: http://localhost:9090
- Loki: http://localhost:3100

O usuario/senha temporarios do Airflow standalone sao gerados pelo servico; consulte
`docker compose logs airflow`. As portas publicadas estao limitadas a `127.0.0.1`.

### API de scoring e artefato ONNX

O endpoint `POST /v1/credit-risk/score` recebe de 1 a 32 aplicações com `contract_version: "1.0"`
e exatamente as 13 features do baseline: `annual_income`, `monthly_income`,
`debt_to_income_ratio`, `credit_score`, `loan_amount`, `loan_term`, `num_of_open_accounts`,
`total_credit_limit`, `delinquency_history`, `public_records`, `num_of_delinquencies`,
`employment_status` e `loan_purpose`. Categorias não vistas são aceitas pelo contrato e ignoradas
pelo encoder. Campos extras, campos ausentes, números não finitos, tipos incorretos, categorias
vazias e lotes fora do limite são rejeitados com `422 INVALID_INPUT_SCHEMA`, sem ecoar detalhes do
payload.

A resposta contém `default_probability`, `repayment_probability`, `model_version` e IDs técnicos
de resposta; não contém decisão de crédito nem classe decisória. `503 MODEL_UNAVAILABLE` indica
que o artefato não foi configurado ou não passou pela validação de integridade/contrato.
`500 INFERENCE_FAILED` é sanitizado e não inclui dados ou detalhes internos.

Para servir o artefato local produzido pelo `fit`, configure os caminhos exatos do modelo e
manifesto antes de iniciar a API. O nome imutável do modelo está em `manifest.json`:

```powershell
$manifest = Get-Content reports/stage1/fit/onnx/manifest.json | ConvertFrom-Json
$env:CREDIT_RISK_MODEL_PATH = "reports/stage1/fit/onnx/$($manifest.model_file)"
$env:CREDIT_RISK_MODEL_MANIFEST_PATH = "reports/stage1/fit/onnx/manifest.json"
just api
```

Sem essas variáveis, a API continua ativa para health/metrics, mantém readiness indisponível e
bloqueia scoring. Não monte o dataset ou credenciais na imagem Docker. `just api-image-smoke`
constrói a imagem e verifica liveness, readiness esperada sem modelo, métricas e execução como
UID não privilegiado `10001`. O deploy AWS e a configuração de volumes/segredos permanecem
pendentes de infraestrutura e hosting aprovados.

## Etapa 3 — Observabilidade de pipelines e modelos

Use Docker Compose 2.23.1 ou superior para os serviços de apoio. A API e o exporter batch
executam no host, cada um em seu terminal. A configuração de rede de desenvolvimento permite
que o Docker acesse as portas 8000 e 9100 do host. Restrinja o acesso a essas portas pelo firewall.

```powershell
just api
just exporter
```

Em outro terminal, inicie, confira ou encerre os serviços. Em um host Docker Linux, ative o
perfil `linux-metrics` com `just services-up-linux-metrics` para incluir o cAdvisor.

```powershell
just services-up
just services-status
just services-down
```

O Compose inicia os serviços de apoio. Execute os comandos DVC/`just` separadamente ou dispare a
DAG manualmente pelo Airflow. O Prometheus coleta `/metrics` diretamente da API e do exporter.
Os destinos padrão são `host.docker.internal:8000` e `host.docker.internal:9100`. Configure
`CREDIT_RISK_API_TARGET` e `CREDIT_RISK_EXPORTER_TARGET` na `.env` para alterar os destinos.
Por padrão, Airflow grava eventos batch em `/var/log/credit-risk/batch`, que corresponde a
`logs/batch` no host. Para isolar um smoke ou execução local, defina `CREDIT_RISK_EVENTS_DIR` para
a pasta no host e `CREDIT_RISK_AIRFLOW_EVENTS_DIR` para a pasta correspondente dentro do container.
As portas publicadas pelo Compose se limitam a `127.0.0.1`. Em Linux, configure `AIRFLOW_UID`
com o UID do usuário que possui o diretório `logs/` quando usar o Airflow com volume bind.
[Rede no Docker Desktop](https://docs.docker.com/desktop/features/networking/networking-how-tos) ·
[Configurações do Compose](https://docs.docker.com/reference/compose-file/configs/)

O painel **Credit Risk · Observabilidade** é provisionado na pasta **Credit Risk** do Grafana.
Ele mostra disponibilidade dos scrapes, readiness, tráfego e erros HTTP, p95 de latência,
status, volume e falhas por etapa, drift e a versão mais recente do baseline. Os painéis por
período comparam T0, T1 e T2 no último relatório sintético concluído. Com cAdvisor, o dashboard
exibe CPU, memória, mudanças de início e indisponibilidade dos contêineres Linux. A disponibilidade
dessas métricas no Docker Desktop depende do acesso do cAdvisor aos metadados do Docker. Caso o
projeto passe a monitorar o host Windows, a fonte prevista é o `windows_exporter`.

| Métrica | Emissor e interpretação |
| --- | --- |
| `credit_risk_http_requests_total` | API, contador de requisições por método, rota conhecida e status |
| `credit_risk_http_request_duration_seconds` | API, histograma de duração em segundos por método e rota |
| `credit_risk_model_ready` | API, indicador 0/1 por versão de modelo. `unavailable` identifica a fase sem modelo servido |
| `credit_risk_pipeline_runs_total` | Exporter, contador de tentativas concluídas por etapa e status |
| `credit_risk_pipeline_last_success` | Exporter, indicador 0/1 para a tentativa mais recente de cada etapa |
| `credit_risk_pipeline_last_completion_timestamp_seconds` | Exporter, horário UTC Unix de conclusão da última tentativa |
| `credit_risk_pipeline_duration_seconds` | Exporter, histograma de duração em segundos por etapa |
| `credit_risk_pipeline_rows_total` | Exporter, registros lidos, aceitos ou rejeitados por etapa. Uma etapa pode ler os mesmos registros para períodos distintos |
| `credit_risk_data_contract_failures_total` | Exporter, ocorrências de violações por tipo de regra. Uma linha pode violar várias regras |
| `credit_risk_drift_checks_total` | Exporter, comparações sintéticas por cenário, tipo e resultado |
| `credit_risk_drift_alerts_total` | Exporter, contador reservado para alertas operacionais. Os cenários sintéticos atuais aparecem em `drift_checks_total` |
| `credit_risk_drift_default_prevalence`, `credit_risk_drift_unemployed_fraction` | Exporter, frações de inadimplência e desemprego por cenário e período |
| `credit_risk_drift_pr_auc` | Exporter, PR-AUC de inadimplência por cenário e período |
| `credit_risk_drift_income_psi_max` | Exporter, maior PSI das duas colunas de renda em relação a T0, por cenário e período |
| `credit_risk_inference_duration_seconds` | Exporter, histograma em segundos por chamada batch do baseline mais recente |
| `credit_risk_inference_errors_total` | Exporter, erros batch de contrato de features, inferência ou probabilidades inválidas |
| `credit_risk_batch_model_info` | Exporter, amostra com o fingerprint do baseline mais recente |
| `credit_risk_exporter_source_up` | Exporter, indicador 0/1 do último ciclo de ingestão por fonte |

Cada tentativa gera um evento JSONL agregado e atômico em `logs/batch/`. O exporter persiste
os eventos em `logs/exporter/events.sqlite3` e deduplica pela chave técnica original, inclusive
após reiniciar. Preserve o SQLite para manter o histórico dos contadores. Os identificadores
técnicos de eventos e execuções ficam nos registros de operação, fora dos labels Prometheus.
Use o fingerprint `execution` do evento para correlacionar os estágios com o run do MLflow e o
manifesto DVC. Os relatórios Evidently, os parâmetros, as métricas de avaliação e a linhagem
continuam no mesmo run MLflow. Quando o DVC reaproveita um estágio, o exporter preserva as
métricas da última tentativa executada.

As regras locais do Prometheus sinalizam a última falha de ingestão ou contrato e a
indisponibilidade de uma fonte batch. O Grafana exibe os alertas ativos. Os resultados dos
cenários de drift são exploratórios e os limites operacionais aguardam aprovação.

Alloy acompanha os JSONL da API (`logs/api/http.jsonl`) e do batch, incluindo as tarefas executadas
pelo Airflow. Para os logs nativos dessas tarefas, encaminha somente um resumo de severidade.
No Grafana Explore, consulte `{job="credit-risk-pipeline"} | json` ou
`{job="credit-risk-api"} | json`. Os labels de log são fixos por origem. A política de retenção
e descarte fica sujeita à revisão de governança. [Processamento de logs no Alloy](https://grafana.com/docs/alloy/latest/reference/components/loki/loki.process/)

O workflow `Observability smoke` verifica o lockfile, o lint e os testes e executa os estágios DVC
com dados sintéticos. O smoke do Compose valida health, scrapes, métricas de contêineres, o
dashboard e a entrega dos logs da API ao Loki. Ele verifica que a inicialização dos serviços
deixa o diretório de eventos vazio. Em um passo separado, o CI dispara a DAG com um fixture
inválido e verifica o bloqueio das tarefas dependentes, o alerta e os logs sanitizados.

### AWS

O transporte opcional usa o grupo `aws-observability`, `CREDIT_RISK_EVENTS_S3_BUCKET` e
`CREDIT_RISK_EVENTS_S3_PREFIX` nos workers e no exporter. Use IAM do ambiente com `PutObject`
no prefixo para o produtor e `ListBucket` restrito ao prefixo mais `GetObject` para o exporter.
O exporter usa a mesma chave de deduplicação e exige um volume persistente para o SQLite.
As configurações de transporte ficam vazias no ambiente local.

O fragmento `monitoring/aws/prometheus-receiver.yaml` prepara o scrape pull no ADOT. Permanecem
pendentes a seleção do backend Prometheus, do Grafana e da hospedagem do exporter e do Airflow,
além da conta, rede, permissões e destino de logs. Após aprovação, associe a saída do ADOT ao
backend escolhido. Use `CREDIT_RISK_API_LOG_FILE=-` e o driver `awslogs` no ECS para encaminhar
stdout da API ao CloudWatch Logs. O batch com S3 configurado emite o mesmo resumo sanitizado em
stdout. A validação do CloudWatch Container Insights em ECS/Fargate depende do ambiente AWS
provisionado. [Coleta Prometheus com ADOT](https://docs.aws.amazon.com/prometheus/latest/userguide/AMP-onboard-ingest-metrics-OpenTelemetry.html) ·
[Container Insights para ECS](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/deploy-container-insights-ECS.html)

## Dados e reproducibilidade

Use `just dvc-status` para verificar o estado local dos dados. Se o CSV original estiver fora do
workspace, copie-o para `data/raw/loan_dataset_20000.csv` e confira o MD5
`8e59d5aab11b1bdd63d603c49bf3d557` e o SHA-256
`8a9579d43c4fd310a1260c0e7955bf3562d6983285de79da196189271f95da77`. Reponha o objeto no cache
local com o comando abaixo.

```powershell
uv run --group training dvc commit data/raw/loan_dataset_20000.csv.dvc
```

O remote DVC padrao desta copia e um diretorio local relativo fora do repositorio:
`../dvc-storage/credit-risk`. Ele facilita reproduzir `dvc push`/`dvc pull` na mesma maquina, mas
nao e remoto compartilhado, backup externo nem armazenamento AWS. Use `just dvc-push` para enviar
os objetos ao remote local. Mantenha dados, credenciais e `.env` fora do Git; a configuracao de
remote compartilhado continua pendente da decisao de armazenamento e acesso.

## Etapa 4 — Governança, privacidade e análise causal

### Finalidade e condição de liberação

O protótipo demonstra validação de qualidade, treinamento de um baseline e detecção de mudanças
simuladas em ambiente controlado. Use fixtures sintéticos em testes e no CI. A inferência local da
API e o score permanecem exploratórios e não autorizam decisões reais. Qualquer uso para aprovar,
recusar ou precificar crédito, processar dados reais de solicitantes ou iniciar um piloto depende
de liberação formal do controlador. A API implementa inferência ONNX para o contrato do baseline,
mas só fica pronta quando recebe um artefato validado; isso não promove o modelo nem libera uso
real. O baseline permanece no MLflow Tracking em caráter exploratório.

**Base legal, jurisdição, responsáveis e prazos de retenção estão pendentes de aprovação.** Antes
da liberação, o controlador deve validar com a assessoria jurídica a origem, licença e permissão
de uso do dataset, a finalidade e a base legal de cada tratamento, a necessidade dos campos, os
papéis e acessos, o atendimento aos titulares, a retenção e a resposta a incidentes. Risco de
Crédito e Privacidade devem aprovar a validação temporal, a avaliação de equidade e os critérios de
uso. Enquanto as aprovações estiverem pendentes, mantenha dados reais de solicitantes fora da
ingestão e a promoção do modelo bloqueada. O CLI verifica esquema e identidade do arquivo. A
liberação de uma fonte é responsabilidade de quem administra o acesso ao ambiente. [Lei Geral de Proteção de Dados Pessoais](https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709compilado.htm)

### Inventário e classificação dos dados

O cabeçalho do CSV referenciado pelo DVC contém os 22 campos abaixo. A inspeção do arquivo e o
contrato estrito permitem verificar a ausência de colunas de nome, CPF, endereço, e-mail, telefone
e identificadores de pessoa ou de solicitação. A procedência foi verificada contra o arquivo da
versao 2 do Kaggle por nome, tamanho e SHA-256. A pagina descreve o conjunto como sintetico e
declara Apache 2.0; isso nao estabelece representatividade populacional. As exclusoes indicadas
ocorrem na selecao de features. Os atributos de origem continuam no CSV e podem aparecer nas
estatisticas agregadas do perfil.
[Ponteiro DVC](data/raw/loan_dataset_20000.csv.dvc) · [Contrato Pandera](src/credit_risk/training/contracts.py)

| Campos | Classificação operacional | Finalidade e uso atual |
| --- | --- | --- |
| `age`, `gender`, `marital_status`, `education_level` | Demográficos de acesso restrito pelo risco de discriminação e reidentificação | Validação do CSV e perfil agregado. Excluídos do baseline. Auditoria de equidade condicionada a aprovação e acesso segregado. |
| `annual_income`, `monthly_income`, `employment_status`, `debt_to_income_ratio` | Socioeconômicos e financeiros de acesso restrito | Preditores provisórios para avaliação offline. Renda e vínculo de emprego também integram o cenário de Data Drift. |
| `credit_score`, `num_of_open_accounts`, `total_credit_limit`, `delinquency_history`, `public_records`, `num_of_delinquencies` | Histórico e indicadores de crédito de acesso restrito | Preditores provisórios. Confirmar a semântica, a origem e a data de cada consulta ou cálculo. |
| `loan_amount`, `loan_term`, `loan_purpose` | Dados de solicitação ou contrato de acesso restrito | Preditores provisórios. Confirmar se valor e prazo correspondem ao pedido original. Restringir o uso de finalidade, que inclui a categoria `Medical`. |
| `interest_rate`, `installment`, `grade_subgrade` | Condições e classificação de risco de acesso restrito | Excluídos do baseline pelo risco de refletir precificação ou decisão anterior. |
| `current_balance` | Saldo financeiro de acesso restrito | Excluído até confirmar o momento da medição e se o saldo inclui o empréstimo em análise. |
| `loan_paid_back` | Resultado de pagamento de acesso restrito | Alvo de treino e avaliação. `0` indica inadimplência e `1` indica pagamento segundo o dicionário informado. A maturação e a origem dos rótulos precisam ser confirmadas. |

Combinações de idade, renda e histórico de crédito podem permitir reidentificação. A classificação
da tabela orienta acesso e minimização. A condição de dado pessoal ou sensível na LGPD depende do
contexto, inclusive de inferências possíveis a partir de categorias como `Medical`. Trate a fonte
e os artefatos vinculáveis como restritos até avaliação de reidentificação e revisão jurídica.
Hashes, posições de linhas e IDs de execução servem à rastreabilidade. A posição de uma linha
pode ser vinculada ao CSV quando se tem acesso à fonte. Se uma finalidade aprovada exigir vincular
registros, use pseudônimos sem significado próprio e guarde a tabela de correspondência em um
ambiente separado, criptografado e com acesso auditado. [LGPD, arts. 5º e 12](https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709compilado.htm)

### Fluxo, acesso e controles de privacidade

| Fluxo e destinos | Proteção aplicada e acesso necessário |
| --- | --- |
| CSV e cache DVC → Pandera → treino, validação e holdout | O Git guarda o ponteiro DVC. O CSV e o cache ficam no ambiente de trabalho; o remote DVC local em `../dvc-storage/credit-risk` não é compartilhado nem constitui backup externo. O contrato rejeita colunas extras e comunica falhas por regra e contagem. O treino usa 13 features e o alvo, e o preprocessamento é ajustado apenas no treino. Reserve o acesso à fonte e ao cache para quem executa ou audita o pipeline. |
| Batch local ou Airflow → `reports/`, DVC e MLflow | Partições, snapshots e predições individuais são processados em memória. `splits.json` e manifestos conservam posições de linhas, e os HTML e JSON publicam resumos estatísticos, como distribuições e extremos. O MLflow armazena uma cópia dos artefatos publicados e do modelo serializado. Restrinja download e compartilhamento. Antes de divulgar resumos, revise recortes pequenos, extremos e vínculos com a fonte. |
| API e batch → JSONL → Alloy/Loki e exporter/Prometheus → Grafana | A telemetria estruturada da aplicação usa rotas conhecidas, estados, contagens e durações, sem corpo HTTP, query, credenciais, features nem scores individuais. Alloy encaminha uma versão reduzida à severidade para os logs nativos de tarefas Airflow. Os logs originais de tarefa permanecem no volume do Airflow e exigem acesso restrito. Perfis do Grafana para operação precisam apenas de painéis e logs sanitizados. |
| Transporte previsto na AWS | O transporte opcional para S3 foi implementado para resumos batch sanitizados. Permissões por prefixo, coleta ADOT e encaminhamento para CloudWatch dependem da implantação. A implantação deve separar acessos a telemetria, dados, modelos e administração. |

**Privacy by Design.** A validação na entrada, a seleção explícita de features e a sanitização na
emissão limitam os dados usados para cada finalidade. Reconstruir os snapshots em memória evita
cópias de linhas em disco. O CI usa dados sintéticos. A imagem da API usa usuário não privilegiado.
Use modelos serializados
somente a partir do armazenamento confiável do projeto. [Pipeline DVC](dvc.yaml) · [CI](.github/workflows/observability.yml) · [Dockerfile](Dockerfile)

**Privacy by Default.** As portas publicadas pelo Compose estão restritas ao loopback. API e
exporter no host escutam nas interfaces de rede para o scrape pelo Docker, com acesso a restringir
pelo firewall. O Loki local opera sem autenticação e os serviços locais são de desenvolvimento.
Para ambientes compartilhados, exigir acesso negado por padrão, identidades por função, privilégios
mínimos e revisão de acessos. Proteger endpoints, armazenamento e backups com autenticação,
TLS, criptografia em repouso e gestão de segredos. Treino e orquestração precisam ler a fonte. A
operação lê telemetria e a administração controla acesso, retenção e descarte. [Compose](docker-compose.yml) · [Configuração Loki](monitoring/loki/config.yml)

### Responsabilidades, auditoria e resposta a incidentes

- **Controlador.** Define finalidade, dados autorizados, base legal, retenção, compartilhamentos e
  critérios de liberação. Mantém o registro das operações, responde aos titulares e avalia a
  necessidade de relatório de impacto com Privacidade e assessoria jurídica.
- **Operador, quando houver.** Executa ingestão, processamento e guarda conforme as instruções
  documentadas do controlador. Restringe e registra os acessos sob sua responsabilidade, apoia
  o descarte e informa incidentes ao controlador.
- **Encarregado e áreas de apoio.** O encarregado, conforme a obrigação aplicável, orienta o
  tratamento e atua como canal com titulares e ANPD. Segurança executa a contenção e a investigação.
  Privacidade, Jurídico e Risco de Crédito revisam as autorizações do ambiente e do modelo.

A designação formal das pessoas ou organizações responsáveis, seus contatos e os acessos por função
fica pendente de aprovação. As definições acima orientam a designação. [Guia da ANPD sobre agentes de tratamento e encarregado](https://www.gov.br/anpd/pt-br/centrais-de-conteudo/materiais-educativos-e-publicacoes/guia-orientativo-para-definicoes-dos-agentes-de-tratamento-de-dados-pessoais-e-do-encarregado)

**Auditoria.** DVC e MLflow registram linhagem do dataset, split, versão do código, modelo e
artefatos. Antes do piloto, o controlador deve estabelecer uma trilha protegida de concessões e
revogações de acesso, leituras, downloads, mudanças de permissões, aprovações e descartes, com
responsável, data e referência do recurso. Os logs operacionais atuais cobrem a execução e a saúde
dos serviços. [Publicação no MLflow](src/credit_risk/training/tracking.py)

**Incidente.** Quem identificar exposição deve acionar Segurança e Privacidade pelo canal a
designar. A equipe deve conter o acesso, preservar evidências restritas, identificar os dados e
titulares possivelmente afetados e registrar as medidas tomadas. O operador informa o controlador
sem demora injustificada. O controlador avalia risco ou dano relevante com o encarregado e a
assessoria jurídica e comunica a ANPD e os titulares quando exigido, no prazo aplicável. Após a
contenção, registre correções e verifique o retorno seguro da operação. [Comunicação de incidente de segurança à ANPD](https://www.gov.br/anpd/pt-br/canais_atendimento/agente-de-tratamento/comunicado-de-incidente-de-seguranca-cis)

### Retenção e descarte

Os **prazos de todos os itens abaixo estão pendentes**. O plano propõe os eventos a partir dos
quais contar a retenção e os mecanismos de descarte. Antes do piloto, o controlador deve aprovar
com a assessoria jurídica os eventos, prazos, exceções de conservação, responsáveis e evidências
por ambiente. Retenções padrão dos serviços precisam ser revisadas. [LGPD, arts. 15 e 16](https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709compilado.htm)

| Dados e cópias | Evento inicial proposto | Mecanismo de descarte a validar |
| --- | --- | --- |
| CSV, cache DVC e eventual remote S3 | Encerramento da finalidade ou retirada da versão | Remover as cópias do workspace e inventariar referências e projetos que compartilham o cache antes da limpeza DVC. No S3, incluir versões anteriores e réplicas. |
| Manifestos, perfis, sumários e relatórios HTML | Encerramento da avaliação correspondente | Eliminar arquivos de `reports/`, saídas por execução do Airflow, cópias no MLflow, caches DVC e exports autorizados. |
| Runs, bundles de modelos e metadados no MLflow | Encerramento do experimento ou retirada da versão aprovada | Desativar uso, identificar dependências e aliases quando aplicável e concluir a remoção permanente de metadados e artefatos. Verificar o armazenamento de artefatos após a operação. |
| Eventos JSONL, SQLite do exporter, logs nativos Airflow, Loki e eventual CloudWatch | Geração do evento | Aplicar rotação e expiração coordenadas no host, volumes, Loki, exporter e destinos AWS. Conferir resumos replicados, checkpoints e cópias exportadas. |
| Métricas Prometheus e de eventual backend gerenciado | Geração da amostra | Configurar expiração da série conforme o ambiente e verificar cópias exportadas ou replicadas. |
| Backups e cópias temporárias de qualquer classe | Evento da classe de origem e ciclo aprovado de backup | Aplicar a política aprovada a backups e réplicas. Se houver conservação obrigatória, restringir a restauração e reaplicar descartes ao restaurar. |

A execução do descarte exige aprovação, inventário das cópias e registro da verificação de remoção
ou de exceção autorizada. `just services-down` preserva os volumes do Compose. A marcação de
exclusão no MLflow ou em bucket S3 versionado pode deixar
cópias recuperáveis. [Limpeza do DVC](https://doc.dvc.org/command-reference/gc) · [Limpeza do MLflow](https://mlflow.org/docs/latest/api_reference/cli.html#gc) · [Retenção do Loki](https://grafana.com/docs/loki/latest/operations/storage/retention/) · [Versões de objetos no S3](https://docs.aws.amazon.com/AmazonS3/latest/userguide/DeletingObjectVersions.html)

### Hipóteses causais e limites de uso

O grafo organiza hipóteses na ordem de ocorrência, da solicitação ao pagamento. `M0` e `M1`
representam contextos econômicos de momentos diferentes. `F` é a capacidade de pagamento durante
o contrato, uma variável que o CSV não observa. `S` representa a hipótese de seleção por
elegibilidade e aceite, cuja presença na fonte precisa ser verificada. `Y` é o desfecho de
inadimplência após a janela de observação.

```mermaid
flowchart LR
    M0["Contexto econômico na originação<br/>emprego, inflação e juros"]
    P["Perfil na solicitação<br/>renda, emprego e histórico de crédito"]
    C["Condições ofertadas<br/>valor, prazo, taxa e parcela"]
    S["Seleção da amostra<br/>elegibilidade e aceite"]
    M1["Choques econômicos durante o contrato"]
    F["Capacidade de pagamento durante o contrato"]
    Y["Inadimplência após a janela de observação"]
    M0 -->|H1| P
    M0 -->|H2| C
    P -->|H3| C
    P -->|H4| F
    M1 -->|H5| F
    C -->|H6| F
    F -->|H7| Y
    P -->|H8| S
    C -->|H9| S
```

| Hipótese | Justificativa e pressuposto a verificar | Referência |
| --- | --- | --- |
| H1 · Contexto na originação → perfil | Emprego e renda real dependem do mercado de trabalho e dos preços. Seriam necessárias a data da solicitação, a região e medidas compatíveis com o perfil. | [BCB, ciclos econômicos][bcb-ciclos] |
| H2 · Contexto na originação → condições | Custo de captação e condições de oferta podem afetar a taxa e as condições ofertadas. O repasse pode variar com produto, credor e período. | [Federal Reserve, crédito sem garantia][fed-oferta] |
| H3 · Perfil → condições | A avaliação do credor pode usar histórico, score e renda na precificação. A hipótese exige que esses atributos precedam a oferta. | [Federal Reserve, precificação][fed-preco] |
| H4 · Perfil → capacidade de pagamento | Renda disponível e compromissos prévios na solicitação podem influenciar a folga financeira posterior. Seria preciso acompanhar mudanças de renda e de dívidas. | [BCB, comprometimento de renda][bcb-renda] |
| H5 · Choques durante o contrato → capacidade de pagamento | Desemprego e perda de renda real podem reduzir a renda disponível durante o contrato. A análise exigiria datas e exposição aos choques após a originação. | [Boston Fed, desemprego e inadimplência][fed-choques] |
| H6 · Condições → capacidade de pagamento | Taxa, valor e prazo afetam o serviço da dívida e a renda disponível. A análise pressupõe conhecer os termos contratados e a evolução das parcelas. | [BCB, comprometimento de renda][bcb-renda] |
| H7 · Capacidade de pagamento → inadimplência | Menor folga financeira pode aumentar o risco de atraso. É preciso observar a janela contratual, distinguir atraso de não pagamento integral e confirmar o significado do rótulo. | [Ganong e Noel, liquidez e inadimplência][aer-liquidez] |
| H8 · Perfil → seleção | Critérios de elegibilidade podem filtrar perfis antes da contratação. É preciso conhecer as regras de inclusão e ter dados de quem solicitou e ficou fora. | [Estudo de crédito ao consumidor, seleção][fed-selecao] |
| H9 · Condições → seleção | Taxa e prazo ofertados podem influenciar o aceite. É preciso distinguir oferta, aceite, contratação e inclusão no CSV. | [Estudo de crédito ao consumidor, seleção][fed-selecao] |

As referências vêm de outras carteiras e sustentam a formulação das hipóteses. Antes de qualquer
análise causal, especialistas de Crédito, Economia e Privacidade devem revisar as arestas, a ordem
temporal, o desfecho e a seleção. Política do credor, região, produto, patrimônio, despesas e
endividamento prévio podem confundir relações entre condições e pagamento. Uma amostra restrita a
contratos aceitos ou com rótulos já disponíveis pode distorcer associações e limitar a aplicação
das métricas à população de solicitantes.

O CSV carece de datas, fatores macroeconômicos observados, histórico de aprovação e renovação,
e uma janela de maturação verificável. A origem e a representatividade da amostra estão pendentes.
O holdout aleatório mede desempenho nessa amostra e o uso futuro exige validação temporal com
desfechos maduros. Campos gerados na precificação ou atualizados após a contratação podem introduzir
leakage. A exclusão de atributos demográficos reduz a exposição direta, enquanto renda, emprego e
histórico de crédito podem funcionar como proxies. Uma auditoria de equidade exige protocolo,
acesso e critérios aprovados para comparar cobertura, erros e calibração por grupo.

Os períodos T0/T1/T2 são cenários sintéticos baseados nas mesmas linhas do holdout. Data Drift
altera renda nominal e a fração de linhas com `Unemployed`, preservando os rótulos. Essa fração
descreve o lote simulado. Concept Drift altera rótulos e preserva os atributos e a distribuição
dos scores. As comparações mostram a resposta do monitoramento a mudanças programadas. O CSV e
as simulações são insuficientes para estimar efeitos causais, comprovar degradação real ou
justificar decisões sobre solicitantes.

[bcb-ciclos]: https://www.bcb.gov.br/content/ri/relatorioinflacao/201109/RELINF201109-ri201109b7p.pdf
[bcb-renda]: https://www.bcb.gov.br/content/publicacoes/ref/202610/RELESTAB202610-refPub.pdf#page=72
[fed-oferta]: https://www.federalreserve.gov/econres/feds/lending-standards-and-borrowing-premia-in-unsecured-credit-markets.htm
[fed-preco]: https://www.federalreserve.gov/econres/notes/feds-notes/examining-the-relationship-between-loan-pricing-and-credit-risk-20250924.html
[fed-choques]: https://www.bostonfed.org/home/publications/research-department-working-paper/2015/cant-pay-or-wont-pay-unemployment-negative-equity-and-strategic-default.aspx
[aer-liquidez]: https://www.aeaweb.org/articles?id=10.1257/aer.20181243
[fed-selecao]: https://www.federalreserve.gov/newsevents/conferences/adverse-selection-on-maturity.pdf
