import jieba
import fasttext
from sklearn.preprocessing import StandardScaler
from langchain.embeddings.base import Embeddings
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document
from sklearn.cluster import KMeans

def split_words(source_pth, save_pth,read=False):
    """
    对文本进行分词处理
    :param source_pth: 原始文本文件路径
    :param save_pth: 分词后文本文件路径
    """
    if read : return
    with open(source_pth,"r",encoding="utf-8") as f:
        lines=[" ".join(list(jieba.cut(i.strip()))) for i in f.readlines()]
    with open(save_pth,"w",encoding="utf-8") as f:
        f.writelines("\n".join(lines))

def fasttext_model(corpus_path, model_path, read = True):
    """
    训练或加载FastText模型
    :param corpus_path: 语料文件路径
    :param model_path: 模型保存路径
    :param read: 是否读取已存在模型
    :return: 训练好的FastText模型
    """
    if read:
        model = fasttext.load_model(model_path)
    else:
        model = fasttext.train_unsupervised(
            corpus_path,
            model='skipgram',  # 也可以选择'cbow'
            dim=128,           # 词向量维度
            ws=5,              # 上下文窗口大小
            minCount=5,        # 最小词频
            epoch=5,           # 训练轮数
        )
        model.save_model(model_path)
    return model

def normalize(vector):
    """
    数据标准化预处理
    :param vector: 输入向量
    :return: 标准化后的向量
    """
    sq = sum([s**2 for s in vector])**0.5
    return [s/sq for s in vector]


class CustomEmbeddings(Embeddings):
    def __init__(self,model):
        self.model=model
    def embed_documents(self, texts) :
        """将文档转换为嵌入向量"""
        results=[ self.embed_query(text) for text in texts]
        return results
    def embed_query(self, word: str):
        """数据标准化预处理"""
        return normalize(self.model[word])

def FAISS_build(documents,embeddings,index_path,read=True):
    """
    构建FAISS索引
    :param documents: 文档列表
    :param embeddings: 嵌入模型
    :param index_path: 索引保存路径
    :param read: 是否读取已存在索引

    """
    if read:
        db = FAISS.load_local(index_path,embeddings,allow_dangerous_deserialization=True)

    else:
        db = FAISS.from_documents(documents, embeddings)
        db.save_local(index_path)
    return db

if __name__ == '__main__':
    flag = False # 是否读取已存在模型
    n_clusters = 5 # 聚类数量

    # jieba分词
    split_words("news.txt","datacorpus",read=flag)
    print("分词完成") 

    # fasttext模型训练读取
    model = fasttext_model("datacorpus","fasttext.model",read=flag)
    print(f"fasttext模型训练完成,词数{len(model.get_words())}")

    embeddings = CustomEmbeddings(model) # 自定义嵌入模型

    # FAISS索引构建
    with open("news.txt","r",encoding="utf-8") as f:
        documents = [Document(page_content=line.strip()) for line in f.readlines()]
    db = FAISS_build(documents,embeddings,"faiss.index",read=flag) 
    print(f"FAISS索引构建完成,文档数{len(documents)}")
    
    # Kmeans 分类新闻数据
    kmeans = KMeans(
        n_clusters=n_clusters,     # 聚类数量
        init='k-means++',          # 初始化方法
        max_iter=300,              # 最大迭代次数
        n_init=10,                 # 算法运行次数（取最优结果）
        random_state=42,           # 随机种子固定

    )

    # 对文档进行聚类
    docs = [doc.page_content for doc in db.docstore._dict.values()]
    vectors = db.index.reconstruct_n(0, db.index.ntotal)
    kmeans.fit(vectors)
    print("kmeans模型训练完成")

    # 获取聚类标签
    labels = kmeans.labels_
    loss = kmeans.inertia_
    print(f"loss:{loss}")

    # 新闻分类保存
    ans = [[] for i in range(n_clusters)]
    for i in range(len(labels)):
        ans[labels[i]].append(docs[i])
    for i in range(n_clusters):
        with open(f"./ans/ans{i}.txt","w",encoding='utf-8') as f:
            f.writelines('\n'.join(ans[i]))
    print("新闻分类保存完成")

