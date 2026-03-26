from pathlib import Path
from collections import deque

from rag import RAG
from llm_client import LLMClient

def main():
    # Carrega o system prompt
    system_prompt = Path("./system_prompt.txt").read_text(encoding="utf-8")

    # Instanciando o LLM Client
    llm = LLMClient(system_prompt=system_prompt)

    # Instanciando o RAG e indexando knowledge base
    rag = RAG(knowledge_base_path="./data")
    rag.index()

    prompt_history = deque(maxlen=3)

    print("PetVida - Atendimento Virtual.")
    print("Digite 'sair' para encerrar.\n")

    while True:
        user_input = input("Digite sua mensagem\n> ")

        if user_input.lower() == 'sair':
            break

        # Busca contexto relevante via historico de prompts
        prompt_history.append(user_input)
        contexts = rag.search(prompt_history, 2)

        for sentence in contexts:
            print(sentence)

        # Injeta contexto na mensagem
        augmented_input = f"Contexto: {contexts}\n\nPergunta: {user_input}"

        # Envia pra LLM e exibe a resposta
        response = llm.call(augmented_input)
        print(f"\nVera:\n{response}")

if __name__ == "__main__":
    main()