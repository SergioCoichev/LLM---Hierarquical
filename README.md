# LLM Hierarchical Multi-Agent System

Sistema multiagente hierárquico profissional em Python, com roteamento inteligente, execução paralela de agentes especializados e agregação de respostas via LLM.

## Arquitetura

```
Pergunta
   │
   ▼
 Router  (LLM classifica a pergunta e seleciona agentes)
   │
   ▼
 Agentes em paralelo (asyncio.gather)
   │
   ├── finance        → duration, valor presente, VPL, TIR
   ├── credit_risk    → PD, LGD, AUC-ROC, Basileia
   ├── market_risk    → VaR, volatilidade, GARCH, derivativos
   └── football       → Brasileirão, clubes, história
   │
   ▼
 Aggregator  (LLM consolida as respostas em uma resposta final)
```

## Estrutura do Projeto

```
llm-multiagent-system/
├── main.py                          # Entry point (CLI interativo ou pergunta única)
├── pyproject.toml
├── requirements.txt
├── .env.example
│
├── knowledge/                       # Base de conhecimento (arquivos .txt)
│   ├── finance/
│   │   ├── duration.txt
│   │   └── valor_presente.txt
│   ├── credit_risk/
│   │   ├── pd.txt
│   │   ├── lgd.txt
│   │   └── auc.txt
│   ├── market_risk/
│   │   ├── var.txt
│   │   └── volatilidade.txt
│   └── football/
│       ├── brasileirao.txt
│       └── clubes.txt
│
└── src/
    ├── config.py                    # Settings via env vars
    ├── core/
    │   ├── models.py                # Data models (AgentResponse, RoutingDecision, etc.)
    │   ├── base_agent.py            # Abstract base agent (template method pattern)
    │   ├── llm_client.py            # Async OpenAI wrapper
    │   ├── knowledge_loader.py      # Load .txt knowledge files
    │   ├── router.py                # Question classifier / dispatcher
    │   ├── aggregator.py            # Merge multiple agent responses
    │   └── orchestrator.py          # End-to-end pipeline controller
    ├── agents/
    │   ├── finance_agent.py
    │   ├── credit_risk_agent.py
    │   ├── market_risk_agent.py
    │   └── football_agent.py
    └── utils/
        └── logging_setup.py
```

## Instalação

```bash
# Clone o repositório
git clone <repo-url>
cd llm-multiagent-system

# Instale as dependências
pip install -r requirements.txt

# Configure a API key
cp .env.example .env
# Edite .env e adicione sua OPENAI_API_KEY
```

## Uso

### Modo interativo (REPL)

```bash
python main.py
```

### Pergunta única via CLI

```bash
python main.py "O que é duration de Macaulay?"
python main.py "Qual a diferença entre VaR e Expected Shortfall?"
python main.py "Quem é o maior campeão do Brasileirão?"
python main.py "Explique PD e LGD no contexto de Basileia III"
```

### Perguntas multi-domínio

O Router identifica automaticamente quando uma pergunta abrange múltiplos domínios e aciona os agentes relevantes em paralelo:

```bash
python main.py "Compare o risco de crédito com risco de mercado em termos de métricas e modelos"
```

## Configuração

Todas as configurações via variáveis de ambiente (ou `.env`):

| Variável | Padrão | Descrição |
|---|---|---|
| `OPENAI_API_KEY` | — | API key (obrigatória) |
| `LLM_MODEL` | `gpt-4o-mini` | Modelo a utilizar |
| `LLM_TEMPERATURE` | `0.3` | Temperatura do LLM |
| `LLM_MAX_TOKENS` | `2048` | Máximo de tokens na resposta |
| `LLM_OPENAI_BASE_URL` | — | Base URL para APIs compatíveis |
| `LLM_KNOWLEDGE_DIR` | `./knowledge` | Diretório da base de conhecimento |
| `LLM_LOG_LEVEL` | `INFO` | Nível de log (DEBUG, INFO, WARNING, ERROR) |

## Design Patterns

- **Template Method**: `BaseAgent` define o pipeline (build prompt → call LLM → parse); subclasses customizam os prompts.
- **Strategy**: Cada agente é uma estratégia diferente de resposta para seu domínio.
- **Facade**: `Orchestrator` expõe uma interface simples (`ask()`) que encapsula toda a complexidade.
- **Async Parallelism**: Agentes executam em paralelo via `asyncio.gather` para performance.

## Extensão

Para adicionar um novo domínio:

1. Crie uma pasta em `knowledge/novo_dominio/` com arquivos `.txt`.
2. Adicione o domínio em `AgentDomain` (`src/core/models.py`).
3. Crie um novo agente em `src/agents/novo_dominio_agent.py` herdando de `BaseAgent`.
4. Registre o agente em `_AGENT_CLASSES` no `orchestrator.py`.
5. Adicione aliases no `_DOMAIN_ALIASES` do `router.py`.
