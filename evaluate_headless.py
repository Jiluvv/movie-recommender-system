import os
import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from recsys import (
    load_data_from_db,
    build_movie_text,
    get_embeddings,
    recommend_user_content,
    build_user_item_matrix,
    recommend_user_cf,
    hybrid_recommend,
    train_test_split_per_user,
    precision_recall_f1_at_k,
)


def run_quick_eval(conn_str: str, user_sample: int = 100, k: int = 10, test_size: float = 0.2):
    movies, ratings, keywords = load_data_from_db(conn_str)
    movies = build_movie_text(movies, keywords)
    # force TF-IDF for speed
    embeddings = get_embeddings(movies, force_tfidf=True, force_recompute=True)

    train, test = train_test_split_per_user(ratings, test_size=test_size)
    test_items_map = test.groupby('user_id')['movie_id'].apply(list).to_dict()
    users = list(test_items_map.keys())
    if len(users) > user_sample:
        users = list(np.random.choice(users, size=user_sample, replace=False))

    user_item_mat, user_id_to_idx, idx_to_movie_id = build_user_item_matrix(train)

    def content_recommender(u, k=k):
        return recommend_user_content(u, movies, embeddings, train, k=k)

    def cf_recommender(u, k=k):
        return recommend_user_cf(u, train, movies, user_item_mat, user_id_to_idx, idx_to_movie_id, k=k)

    def hybrid_recommender_wrapper(u, k=k):
        return hybrid_recommend(u, movies, embeddings, train, user_item_mat, user_id_to_idx, idx_to_movie_id, alpha=0.7, k=k)

    content_metrics = precision_recall_f1_at_k(content_recommender, users, k, test_items_map=test_items_map)
    cf_metrics = precision_recall_f1_at_k(cf_recommender, users, k, test_items_map=test_items_map)
    hybrid_metrics = precision_recall_f1_at_k(hybrid_recommender_wrapper, users, k, test_items_map=test_items_map)

    # popularity baseline
    popular = movies.sort_values('popularity', ascending=False)['movie_id'].tolist()

    def popular_recommender(u, k=k):
        watched = set(train[train['user_id'] == u]['movie_id'].tolist())
        recs = [m for m in popular if m not in watched]
        return pd.DataFrame({'movie_id': recs[:k]})

    pop_metrics = precision_recall_f1_at_k(popular_recommender, users, k, test_items_map=test_items_map)

    results = pd.DataFrame([
        {'method': 'content_personalized', **content_metrics},
        {'method': 'collaborative', **cf_metrics},
        {'method': 'hybrid', **hybrid_metrics},
        {'method': 'popularity', **pop_metrics},
    ])
    print('Quick evaluation results (sample={} users, k={}):'.format(len(users), k))
    print(results)


if __name__ == '__main__':
    # read conn_str from sadf.py or default
    try:
        from sadf import conn_str
    except Exception:
        conn_str = os.environ.get('CONN_STR', 'postgresql+psycopg2://hongrmuckaev:postgres@localhost:5432/movie_database')

    run_quick_eval(conn_str, user_sample=100, k=10, test_size=0.2)
import os
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix, vstack
from sqlalchemy import create_engine

# Fast headless evaluator
CONN_STR = "postgresql+psycopg2://hongrmuckaev:postgres@localhost:5432/movie_database"


def load_from_db(conn_str: str):
    engine = create_engine(conn_str)
    movies = pd.read_sql('SELECT movie_id, title, overview, popularity FROM movies', engine)
    ratings = pd.read_sql('SELECT user_id, movie_id, rating, timestamp FROM ratings', engine)
    keywords = pd.read_sql("""
    SELECT mk.movie_id, k.name
    FROM movie_keywords mk
    JOIN keywords k ON mk.keyword_id = k.keyword_id
    """, engine)
    return movies, ratings, keywords


def build_text(movies: pd.DataFrame, keywords: pd.DataFrame) -> pd.DataFrame:
    kw = keywords.groupby('movie_id')['name'].apply(lambda x: ' '.join(x)).rename('keywords_text')
    movies = movies.merge(kw, left_on='movie_id', right_index=True, how='left')
    movies['overview'] = movies['overview'].fillna('')
    movies['keywords_text'] = movies['keywords_text'].fillna('')
    movies['text'] = (movies['title'].fillna('') + ' ' + movies['overview'] + ' ' + movies['keywords_text']).astype(str)
    movies = movies.reset_index(drop=True)
    return movies


def train_test_split_per_user(ratings: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    np.random.seed(seed)
    train_idx = []
    test_idx = []
    for uid, g in ratings.groupby('user_id'):
        n = len(g)
        if n == 1:
            train_idx.extend(g.index.tolist())
            continue
        k = max(1, int(np.floor(test_size * n)))
        ids = g.index.tolist()
        test = list(np.random.choice(ids, size=k, replace=False))
        for i in ids:
            if i in test:
                test_idx.append(i)
            else:
                train_idx.append(i)
    return ratings.loc[train_idx].reset_index(drop=True), ratings.loc[test_idx].reset_index(drop=True)


def build_sparse_user_item(train: pd.DataFrame, user_map: Dict[int, int], movie_map: Dict[int, int]):
    rows = [user_map[u] for u in train['user_id']]
    cols = [movie_map[m] for m in train['movie_id']]
    data = train['rating'].astype(float).tolist()
    mat = csr_matrix((data, (rows, cols)), shape=(len(user_map), len(movie_map)))
    return mat


def precision_recall_f1_at_k(recs: List[int], truth: List[int], k: int):
    if len(truth) == 0:
        return 0.0, 0.0, 0.0
    rec_k = recs[:k]
    tp = len(set(rec_k) & set(truth))
    prec = tp / k
    rec = tp / len(truth)
    if prec + rec == 0:
        f1 = 0.0
    else:
        f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1


def evaluate(conn_str: str = CONN_STR, user_sample: int = 100, test_size: float = 0.2, k: int = 10, tfidf_features: int = 5000, nn_neighbors: int = 20):
    t0 = time.time()
    movies, ratings, keywords = load_from_db(conn_str)
    movies = build_text(movies, keywords)
    print(f'Loaded movies={len(movies):,} ratings={len(ratings):,}')

    # map ids
    movie_ids = movies['movie_id'].tolist()
    movie_map = {mid: i for i, mid in enumerate(movie_ids)}
    user_ids = ratings['user_id'].unique().tolist()
    user_map = {uid: i for i, uid in enumerate(user_ids)}

    # small user sample
    if user_sample and len(user_ids) > user_sample:
        sampled_users = list(np.random.choice(user_ids, size=user_sample, replace=False))
    else:
        sampled_users = user_ids

    # TF-IDF (sparse)
    vec = TfidfVectorizer(max_features=tfidf_features, stop_words='english')
    X = vec.fit_transform(movies['text'].tolist())  # shape (n_movies, n_features) sparse

    # split
    train, test = train_test_split_per_user(ratings, test_size=test_size)
    test_map = test.groupby('user_id')['movie_id'].apply(list).to_dict()

    # build sparse user-item train matrix for sampled users
    # restrict to sampled users and movies present in movie_map
    # rebuild user_map for sampled users
    sampled_user_map = {uid: i for i, uid in enumerate(sampled_users)}
    # restrict train to sampled users
    train_s = train[train['user_id'].isin(sampled_users)]
    # ensure movie ids exist in movie_map
    train_s = train_s[train_s['movie_id'].isin(movie_map)]

    # create movie_map_sampled: index by movies list order
    # but CF needs consistent movie indices: use existing movie_map
    user_item = build_sparse_user_item(train_s, sampled_user_map, movie_map)

    # fit neighbors on user-item (rows = sampled users)
    if user_item.shape[0] >= 2:
        nn = NearestNeighbors(n_neighbors=min(nn_neighbors, user_item.shape[0]-1), metric='cosine', algorithm='brute')
        nn.fit(user_item)

    # popularity baseline from train
    pop_rank = train.groupby('movie_id').size().sort_values(ascending=False).index.tolist()

    metrics = {'content': [], 'cf': [], 'hybrid': [], 'pop': []}

    for uid in sampled_users:
        # ground truth
        truth = test_map.get(uid, [])
        if not truth:
            continue

        # content-based: build user profile vector from train
        user_train_movies = train[(train['user_id'] == uid)]['movie_id'].tolist()
        user_train_movies = [m for m in user_train_movies if m in movie_map]
        if len(user_train_movies) == 0:
            continue
        rows = [movie_map[m] for m in user_train_movies]
        user_vec = X[rows].mean(axis=0)  # sparse 1 x n_features
        user_vec = np.asarray(user_vec).ravel()
        content_scores = X.dot(user_vec)
        if hasattr(content_scores, 'A'):
            content_scores = content_scores.A.ravel()
        else:
            content_scores = np.asarray(content_scores).ravel()
        # mask watched
        watched = set(user_train_movies)
        recs_idx = np.argsort(-content_scores)
        content_recs = [movie_ids[i] for i in recs_idx if movie_ids[i] not in watched][:k]

        # CF via nearest neighbors
        cf_recs = []
        if uid in sampled_user_map and user_item.shape[0] >= 2:
            uidx = sampled_user_map[uid]
            distances, neighbors = nn.kneighbors(user_item[uidx], return_distance=True)
            distances = distances.ravel()
            neighbors = neighbors.ravel()
            sims = 1 - distances
            # aggregate neighbor ratings
            # collect neighbor ratings
            neigh_users = [sampled_users[n] for n in neighbors]
            neigh_ratings = train[train['user_id'].isin(neigh_users)]
            # build score dict
            score = {}
            sim_sum = {}
            for sim, nu in zip(sims, neigh_users):
                rows = neigh_ratings[neigh_ratings['user_id'] == nu]
                for _, rr in rows.iterrows():
                    mid = int(rr['movie_id'])
                    if mid in watched:
                        continue
                    score[mid] = score.get(mid, 0.0) + sim * float(rr['rating'])
                    sim_sum[mid] = sim_sum.get(mid, 0.0) + abs(sim)
            cf_scores = {m: (score[m] / (sim_sum[m] + 1e-9)) for m in score}
            cf_recs = [m for m, _ in sorted(cf_scores.items(), key=lambda x: x[1], reverse=True)][:k]

        # hybrid: combine normalized content and cf scores (only where present)
        hybrid_recs = []
        # create combined score across all movies
        combined = {}
        # top content candidates
        for i, mid in enumerate([movie_ids[i] for i in recs_idx[:k*5]]):
            combined[mid] = combined.get(mid, 0.0) + 0.5 * ( (k*5 - i) / (k*5) )
        for i, mid in enumerate(cf_recs):
            combined[mid] = combined.get(mid, 0.0) + 0.5 * ( (len(cf_recs) - i) / len(cf_recs) )
        hybrid_recs = [m for m, _ in sorted(combined.items(), key=lambda x: x[1], reverse=True) if m not in watched][:k]

        # popularity baseline
        pop_recs = [m for m in pop_rank if m not in watched][:k]

        # compute metrics
        for name, recs in [('content', content_recs), ('cf', cf_recs), ('hybrid', hybrid_recs), ('pop', pop_recs)]:
            p, r, f1 = precision_recall_f1_at_k(recs, truth, k)
            metrics[name].append((p, r, f1))

    # aggregate
    results = {}
    for name, vals in metrics.items():
        if not vals:
            results[name] = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
            continue
        arr = np.array(vals)
        results[name] = {'precision': float(arr[:,0].mean()), 'recall': float(arr[:,1].mean()), 'f1': float(arr[:,2].mean())}

    print('Evaluation finished in', round(time.time() - t0, 2), 's')
    print('Results (precision/recall/f1@k=', k, ')')
    for kname, v in results.items():
        print(f'{kname}: precision={v["precision"]:.4f}, recall={v["recall"]:.4f}, f1={v["f1"]:.4f}')


if __name__ == '__main__':
    # quick run with small sample
    evaluate(user_sample=100, test_size=0.2, k=10, tfidf_features=3000, nn_neighbors=10)
from recsys import (
    load_data_from_db,
    build_movie_text,
    get_embeddings,
    recommend_user_content,
    build_user_item_matrix,
    recommend_user_cf,
    hybrid_recommend,
    train_test_split_per_user,
    precision_recall_f1_at_k,
)
import numpy as np

from sadf import conn_str

def run_eval(conn_str: str, sample_users: int = 500, test_size: float = 0.2, k: int = 10):
    print('Loading data')
    movies, ratings, keywords = load_data_from_db(conn_str)
    movies = build_movie_text(movies, keywords)
    print('Building embeddings (TF-IDF fallback if sentence-transformers missing)')
    embeddings = get_embeddings(movies)

    print('Splitting train/test per user')
    train, test = train_test_split_per_user(ratings, test_size=test_size)
    test_items_map = test.groupby('user_id')['movie_id'].apply(list).to_dict()
    users = list(test_items_map.keys())
    if len(users) > sample_users:
        users = list(np.random.choice(users, size=sample_users, replace=False))

    user_item_mat, user_id_to_idx, idx_to_movie_id = build_user_item_matrix(train)

    def content_recommender(u, k=k):
        return recommend_user_content(u, movies, embeddings, train, k=k)

    def cf_recommender(u, k=k):
        return recommend_user_cf(u, train, movies, user_item_mat, user_id_to_idx, idx_to_movie_id, k=k)

    def hybrid_recommender_wrapper(u, k=k):
        return hybrid_recommend(u, movies, embeddings, train, user_item_mat, alpha=0.7, k=k)

    print('Evaluating content...')
    content_metrics = precision_recall_f1_at_k(content_recommender, users, k, test_items_map=test_items_map)
    print('Evaluating collaborative...')
    cf_metrics = precision_recall_f1_at_k(cf_recommender, users, k, test_items_map=test_items_map)
    print('Evaluating hybrid...')
    hybrid_metrics = precision_recall_f1_at_k(hybrid_recommender_wrapper, users, k, test_items_map=test_items_map)

    # popularity baseline
    popular = movies.sort_values('popularity', ascending=False)['movie_id'].tolist()
    def popular_recommender(u, k=k):
        watched = set(train[train['user_id'] == u]['movie_id'].tolist())
        recs = [m for m in popular if m not in watched]
        return {'movie_id': recs[:k]}

    pop_metrics = precision_recall_f1_at_k(lambda u, k=k: __import__('pandas').DataFrame(popular_recommender(u, k)), users, k, test_items_map=test_items_map)

    print('Results (precision, recall, f1)')
    print('content:', content_metrics)
    print('collaborative:', cf_metrics)
    print('hybrid:', hybrid_metrics)
    print('popularity:', pop_metrics)

if __name__ == '__main__':
    run_eval(conn_str, sample_users=500, test_size=0.2, k=10)
