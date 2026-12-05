# AI Tool Usage Disclosure

Throughout this project, Claude was used to understand technical concepts,
explore different approaches and improve the application design.

## 1. Understanding Technical Concepts

Whenever I encountered an unfamiliar concept or needed a deeper
explanation, Claude Opus with high reasoning effort was particularly
helpful.

Some of the concepts explored include:

- Multimodal embeddings and image similarity search.
- Reciprocal Rank Fusion (RRF).
- Multimodal Retrieval-Augmented Generation (RAG).
- Evaluation metrics and experimental methodologies.
- Connecting a local application to a remote GPU server.

These discussions helped me understand the reasoning behind different
approaches, compare their advantages and limitations, and make informed
technical decisions throughout the project.

## 2. Application Design and Development

The initial application I built was a basic functional prototype
demonstrating the pathology image description pipeline. While it
worked, there was considerable room for improvement in terms of
the user interface and overall user experience.

To explore possible improvements, I asked Claude Sonnet to generate
interactive artifacts demonstrating different application layouts
and design ideas.

Using these artifacts as a reference, I worked on improving the
application in the following areas:

- Image upload and description generation interface.
- Side-by-side display of uploaded and retrieved images.
- Presentation of reference captions and source information.
- Match-strength indicators.
- Keyword-based image search.
- Overall application layout and navigation.

The design ideas were adapted to work with my existing retrieval
pipeline, backend services, and remote GPU inference setup.

## 3. Development Assistance

During development, Claude and Claude Code were used for:

- Programming syntax and library-specific questions.
- Understanding unfamiliar functions and APIs.
- Exploring alternative implementation approaches.
- Understanding testing and debugging techniques.

## 4. Documentation

Claude Sonnet 5.5(low effort) was used to help write and edit the README and the files in
`docs/`. The content comes from my own design, experiments and results;
I reviewed every section for accuracy before including it.

## 5. Research and Experimental Decisions

Throughout the project, I retained control over the research direction,
experimental methodology, and technical decisions.

This included:

- Dataset selection and preparation.
- Selection of embedding models.
- Retrieval and ranking strategies.
- Experimental design and comparison baselines.
- Selection of evaluation metrics.
- Analysis and interpretation of results.
- Decisions on which approaches to retain or discard.
- Identification of system limitations and failure cases.

Discussions with Claude were helpful when investigating unexpected
results, understanding why certain approaches performed differently,
and exploring potential improvements.

The final technical decisions, interpretation of experimental
results, and research conclusions remained my responsibility.

## 6. AI Models and Tools Used

| Tool | Purpose |
| --- | --- |
| Claude Opus (High reasoning effort) | Understanding complex technical concepts and exploring different approaches. |
| Claude Sonnet | Generating interactive artifacts for application design and UI improvements. Also for writing docs and Readme |
| Claude Code | Syntax-related questions, debugging, implementation assistance, and code refinement. |

## 7. AI Models Used in the Research Pipeline

LLaVA-Med, Qwen, and the LLM-based evaluator are components of
the research pipeline and are documented separately in the
project methodology.

Their usage is separate from the AI assistance used during
the learning and development process.