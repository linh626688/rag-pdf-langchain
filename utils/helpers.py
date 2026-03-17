def get_sources_citation(source_documents):
    """
    Given a list of document chunks (sources), extract and format 
    a unique list of citations (page numbers).
    """
    if not source_documents:
        return ""
    
    citations = set()
    for doc in source_documents:
        if "page" in doc.metadata:
            # Metadata pages are often 0-indexed in PyPDFLoader, rendering them 1-indexed.
            page_num = doc.metadata["page"] + 1
            citations.add(f"Page {page_num}")
    
    if list(citations):
        citations_str = ", ".join(sorted(list(citations), key=lambda x: int(x.split(" ")[1])))
        return f"\n\n**Nguồn trích dẫn / Sources:** {citations_str}"
    
    return ""
