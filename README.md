# Credit Scoring: Sustentacao e Confiabilidade

Projeto de demonstracao tecnica para contratos de dados, simulacao e deteccao de drift,
observabilidade operacional e governanca de um classificador de risco de credito. O score nao deve
ser usado para aprovar ou recusar credito.

## Estado da implementacao

A fase 0 configura o pacote Python, DVC local, comandos, API de health/metricas e servicos locais
de apoio. Treinamento, validacao de dados, scoring e simulacoes ainda serao implementados nas
etapas seguintes. Airflow roda em imagem de servico Compose; as dependencias do pipeline ficam no
grupo `training` do ambiente uv e nao sao instaladas na imagem enxuta da API.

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
uv sync --all-groups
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

`just validate-data`, `just train`, `just simulate-drift`, `just detect-drift` e `just report-drift`
estao disponiveis como comandos de entrada, mas retornam erro explicito ate que as etapas de
pipeline correspondentes sejam implementadas.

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

## Pipeline em desenvolvimento

As receitas `just validate-data`, `just train`, `just simulate-drift`, `just detect-drift` e
`just report-drift` estao registradas, mas retornam erro explicito enquanto suas implementacoes
estiverem pendentes. Os scripts batch serao executados no host; Compose inicia somente os servicos
de apoio e nao dispara o pipeline.

Prometheus coleta por scrape direto a API em `host.docker.internal:8000/metrics` e o futuro exporter
batch em `host.docker.internal:9100/metrics`. A API inicial retorna readiness indisponivel ate que
um modelo validado seja implementado e carregado. A receita `just api` escuta em `0.0.0.0` para
permitir o scrape pelo Docker; use-a somente em rede de desenvolvimento confiavel e mantenha as
regras de firewall do host restritivas.

## Dados e reproducibilidade

Use `just dvc-status` para verificar o estado local dos dados. O cache DVC local nao e um backup nem
um remote compartilhado. O destino remoto, os acessos e a retencao serao configurados depois da
decisao de armazenamento AWS; nao inclua dados, credenciais ou `.env` no Git.

## Governanca

O plano de governanca, privacidade LGPD, retencao, base legal e limites da analise causal sera
consolidado nesta documentacao na etapa 4, sem presumir decisoes juridicas ou causais.
