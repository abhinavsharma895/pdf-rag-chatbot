from collections import defaultdict

from langchain_community.retrievers import BM25Retriever

from u1.hybrid_search import reciprocal_rank_fusion


class HybridSearchEngine:

    def __init__(self, chunks, vector_store, top_k=4):
        self.chunks = chunks
        self.vector_store = vector_store
        self.top_k = top_k

        # Build BM25 indexes only once
        self.bm25_all = BM25Retriever.from_documents(chunks)
        self.bm25_all.k = top_k

        # Build separate indexes for each source
        source_groups = defaultdict(list)

        for doc in chunks:
            source = doc.metadata.get("source", "")
            source_groups[source].append(doc)

        self.bm25_by_source = {}

        for source, source_docs in source_groups.items():
            retriever = BM25Retriever.from_documents(source_docs)
            retriever.k = top_k

            self.bm25_by_source[source] = retriever

        print("BM25 indexes created successfully!")

    def search(self, question, selected_file="All Documents"):

        # 1. Select the appropriate BM25 index
        if selected_file == "All Documents":
            bm25_retriever = self.bm25_all
            vector_filter = None
        else:
            bm25_retriever = self.bm25_by_source.get(selected_file)

            if bm25_retriever is None:
                return []

            vector_filter = {"source": selected_file}

        # 2. BM25 keyword search
        bm25_results = bm25_retriever.invoke(question)

        # 3. Vector search
        search_kwargs = {"k": self.top_k}

        if vector_filter:
            search_kwargs["filter"] = vector_filter

        vector_retriever = self.vector_store.as_retriever(
            search_kwargs=search_kwargs
        )

        vector_results = vector_retriever.invoke(question)

        # 4. Combine using RRF
        final_results = reciprocal_rank_fusion(
            [bm25_results, vector_results],
            top_n=self.top_k
        )

        return final_results
