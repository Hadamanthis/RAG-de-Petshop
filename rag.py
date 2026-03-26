import chromadb
from pathlib import Path
from collections import deque

class RAG:
    def __init__(self, knowledge_base_path):
        self.knowledge_base_path = knowledge_base_path
        self.client = chromadb.PersistentClient(path='./vector_store')
        self.collection = self.client.get_or_create_collection(name="petvida")

    def index(self):
        knowledge_directory = Path(self.knowledge_base_path)

        for file in knowledge_directory.glob('*.txt'):
            with open(file, 'r', encoding='utf-8') as f:
                file_content = f.read()

                for index, sentence in enumerate(file_content.split("\n\n")):
                    self.collection.upsert(
                        ids=[file.stem + str(index)],
                        documents=[sentence]
                    )

    def search(self, prompt_history, n_results=1):

        # Fazendo a busca pelo contexto dos últimos 4 prompts do usuário
        _query = self.collection.query(query_texts=list(prompt_history), n_results=n_results)

        # Pegando uma lista de listas contendo o retorno de cada uma das entradas do usuário
        query_result = _query.get('documents')

        # Lista rasa com todos os contextos necessários
        flat = [context for sublist in query_result for context in sublist]

        # Removendo contextos duplicados com um Set
        result = list(set(flat))

        return result