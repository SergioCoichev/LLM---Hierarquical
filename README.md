# LLM Hierarchical Multi-Agent System (LangGraph)

Sistema multiagente hierárquico profissional em Python usando **LangGraph**, com roteamento inteligente, execução paralela de agentes via **fan-out/fan-in (Send API)**, e agregação de respostas via LLM.

## Arquitetura

```
                         START
                           │
                           ▼
                        router          (LLM classifica → conditional_edges)
                           │
                    ▼ Send() fan-out ▼
          ┌────────┬────────┬────────┬────────┐
          │finance │credit  │market  │football│    (nodes paralelos)
          │        │_risk   │_risk   │        │
          └────────┴────────┴────────┴────────┘
                    │ fan-in (operator.add) │
                           ▼
                      aggregator        (LLM consolida respostas)
                           │
                           ▼
                          END
```

### Conceitos LangGraph utilizados

| Conceito | Onde |
|---|---|
| **StateGraph** | `src/core/graph.py` — define o grafo de estados |
| **TypedDict State** | `GraphState` em `src/core/models.py` — state compartilhado |
| **Reducer (`operator.add`)** | `agent_responses` — permite fan-in sem sobrescrever |
| **Conditional Edges + `Send()`** | `_route_to_agents()` — fan-out dinâmico para agentes |
| **Nodes** | Funções puras em `src/core/nodes.py` |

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
    │   ├── models.py                # GraphState (TypedDict) + AgentResponse + AgentDomain
    │   ├── nodes.py                 # Node functions: router, agents, aggregator
    │   ├── graph.py                 # StateGraph definition + compile
    │   └── knowledge_loader.py      # Load .txt knowledge files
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

O Router identifica automaticamente quando uma pergunta abrange múltiplos domínios e aciona os agentes relevantes em paralelo via `Send()`:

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

## Design — LangGraph

- **StateGraph**: Grafo explícito com nodes e edges tipados.
- **GraphState (TypedDict)**: State compartilhado que flui por todo o pipeline, com `operator.add` reducer para fan-in.
- **Send() API**: Fan-out dinâmico — o Router decide em runtime quantos e quais agentes acionar.
- **Conditional Edges**: `add_conditional_edges("router", _route_to_agents)` despacha para os agentes selecionados.
- **Fan-in nativo**: Múltiplos agentes convergem para o Aggregator; `operator.add` no campo `agent_responses` garante que resultados paralelos sejam acumulados sem sobrescrever.

## Extensão

Para adicionar um novo domínio:

1. Crie uma pasta em `knowledge/novo_dominio/` com arquivos `.txt`.
2. Adicione o domínio em `AgentDomain` (`src/core/models.py`).
3. Adicione uma nova função `novo_dominio_node()` em `src/core/nodes.py`.
4. Registre o node e edges em `src/core/graph.py`.
5. Adicione aliases no `_DOMAIN_ALIASES` e `_DOMAIN_FOLDER` em `nodes.py`.
