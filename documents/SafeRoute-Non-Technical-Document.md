# SafeRoute: Non-Technical Overview

**Status:** Built and working on a development machine, using simulated AI providers. It has not yet been tried with real AI providers or put online.

## In one sentence

SafeRoute is an AI assistant for a team's own documents that keeps working when an AI provider fails, shows where its answers came from, and asks permission before it takes an important action.

## The problems it solves

| Problem today | What SafeRoute does |
|---|---|
| **AI services fail.** Many products depend on one AI company. When that service is down, slow or frozen, the product stops too. | Connects to several AI providers and moves to another when one fails. |
| **Search misses exact details.** AI search is good at understanding meaning, but can overlook an exact policy number or error code. | Searches by meaning and by exact words, then combines the results. |
| **AI decisions are hard to check.** When an assistant is wrong, it is difficult to see why. | Links answers to their sources and records each step the assistant took. |
| **AI can act without permission.** An assistant that can send or change things can make costly mistakes. | Pauses and waits for a person to approve or reject the action. |

## How it works

SafeRoute has three parts:

1. **The switchboard** sends each question to a working AI provider. If one fails, it tries the next.
2. **The librarian** finds the most relevant passages in the uploaded documents.
3. **The assistant** uses both to complete tasks step by step, and stops for approval when an action has real consequences.

## An example

Priya, a support manager, uploads her company's policy documents and asks:

> "What does policy HR-204 say about carrying over leave? Draft an email to the team about it."

1. SafeRoute finds the passage that mentions **HR-204** exactly, along with related passages about leave.
2. The first AI provider stops responding. The screen says it is switching to a backup, and the work continues.
3. Priya sees an answer with links to the original passages, so she can check it.
4. The assistant drafts the email, then pauses. **Nothing is sent until Priya selects Approve.**
5. The full history stays available for later review.

*Priya and policy HR-204 are fictional. Sending an email is simulated: it is recorded, but nothing is sent.*

## What people will see

- **Documents:** upload files and see when they are ready to search.
- **Chat:** ask questions, follow live progress and open the sources.
- **Search comparison:** see how the different search methods perform on the same question.
- **Assistant activity:** follow each step, and approve or reject actions.
- **Service health:** see which AI providers are working, how fast they are and what they cost. A "Simulate Failure" button shows the backup process in action.

## Who it is for

- **Teams that rely on written knowledge**, such as support, HR, operations and compliance.
- **Engineering teams** that need their AI features to be dependable and easy to inspect.

## What it will not do

- **It will not guarantee correct answers.** AI can still make mistakes. Sources make those mistakes easier to catch.
- **It will not prevent every outage.** If every provider is down, it will say so clearly.
- **It will not keep document text entirely in-house.** Relevant passages are sent to outside AI providers. Confidential files should not be uploaded to the public demo.
- **An answer may restart.** If a provider fails partway through, SafeRoute clears the partial answer and begins again with another provider.

## How success will be measured

The first results for switching and search are in the [README](../README.md#measured-results). They come from simulated providers and made-up documents, so real use will differ. These are the questions being measured:

| Question | Measure |
|---|---|
| Does it stay available? | Share of requests completed while a provider is failing |
| Does it recover quickly? | Time taken to switch to a backup |
| Does it find the right information? | How often the correct passage appears in the top results, for each search method |
| Is it affordable? | Average cost per question |
| Is it safe? | Whether any action requiring approval ran without it (target: zero) |

## Delivery plan

| Phase | What becomes available |
|---|---|
| 1 | Reliable AI connection with automatic backup, a basic health page and a live demo |
| 2 | Document upload, combined search and answers with sources |
| 3 | The step-by-step assistant with human approval |
| 4 | Sign-in, a finished interface and published results |

## Key terms

- **AI provider:** a company that offers AI models as an online service, such as OpenAI, Anthropic or Google.
- **Source link (citation):** a link from an answer to the passage that supports it.
- **Assistant (agent):** AI that can complete several steps, rather than only reply to a message.
- **Human approval:** a required pause until a person allows or rejects an action.
