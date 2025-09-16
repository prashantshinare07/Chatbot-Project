from vector_store import VectorStoreManager

if __name__ == '__main__':
    vsm = VectorStoreManager('vectordb.faiss')
    print('Building index from data/ ...')
    vsm.build_from_data_folder(rebuild=True)
    print('Done.')
