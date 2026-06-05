import os
import hashlib
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

try:
    from sentence_transformers import SentenceTransformer
    _HAS_ST = True
except Exception:
    _HAS_ST = False

try:
    from passlib.hash import bcrypt
    _HAS_PASSLIB = True
except Exception:
    _HAS_PASSLIB = False

try:
    from lightfm import LightFM
    _HAS_LIGHTFM = True
except Exception:
    _HAS_LIGHTFM = False

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
EMB_PATH = os.path.join(DATA_DIR, 'processed', 'embeddings.npy')
VEC_PATH = os.path.join(DATA_DIR, 'processed', 'tfidf_vectorizer.pkl')
MODELS_DIR = os.path.join(DATA_DIR, 'processed', 'models')


def save_lightfm_pack(pack: dict, path: str = None) -> str:
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = path or os.path.join(MODELS_DIR, 'lightfm_pack.pkl')
    try:
        with open(path, 'wb') as f:
            pickle.dump(pack, f)
        return path
    except Exception as e:
        raise


def load_lightfm_pack(path: str = None) -> Optional[dict]:
    path = path or os.path.join(MODELS_DIR, 'lightfm_pack.pkl')
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def save_gnn_pack(pack: dict, path: str = None) -> str:
    """Save GNN pack: model.state_dict + maps."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = path or os.path.join(MODELS_DIR, 'gnn_pack.pkl')
    try:
        model = pack.get('model')
        data = {k: v for k, v in pack.items() if k != 'model'}
        if _HAS_TORCH and model is not None:
            data['state_dict'] = model.state_dict()
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        return path
    except Exception:
        raise


def load_gnn_pack(path: str = None) -> Optional[dict]:
    path = path or os.path.join(MODELS_DIR, 'gnn_pack.pkl')
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        if not _HAS_TORCH:
            # return maps only
            return {k: data[k] for k in data if k != 'state_dict'}
        state = data.get('state_dict')
        users = data.get('users')
        movies = data.get('movies')
        if state is None or users is None or movies is None:
            return data
        # infer emb_dim from state
        user_w = state.get('user_emb.weight')
        emb_dim = user_w.shape[1] if user_w is not None else 32
        model = SimpleGNN(len(users), len(movies), emb_dim=emb_dim)
        model.load_state_dict(state)
        data['model'] = model
        return data
    except Exception:
        return None


def load_data_from_db(conn_str: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    engine = create_engine(conn_str)
    movies = pd.read_sql('SELECT * FROM movies', engine)
    ratings = pd.read_sql('SELECT * FROM ratings', engine)
    keywords = pd.read_sql("""
    SELECT mk.movie_id, k.name
    FROM movie_keywords mk
    JOIN keywords k ON mk.keyword_id = k.keyword_id
    """, engine)
    return movies, ratings, keywords


def init_user_table(conn_str: str) -> None:
    """Create a simple users table if it doesn't exist."""
    engine = create_engine(conn_str)
    with engine.begin() as conn:
        # if table doesn't exist, create it
        r = conn.execute(text("SELECT to_regclass('public.users')")).fetchone()
        if r is None or r[0] is None:
            conn.execute(text(
                """
            CREATE TABLE users (
                user_id SERIAL PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            )
            """
            ))
            return

        # table exists: ensure required columns exist, add if missing
        cols = [row[0] for row in conn.execute(text("SELECT column_name FROM information_schema.columns WHERE table_name='users' AND table_schema='public'")).fetchall()]
        to_alter = []
        if 'email' not in cols:
            to_alter.append('ADD COLUMN email TEXT')
        if 'password_hash' not in cols:
            to_alter.append('ADD COLUMN password_hash TEXT')
        if 'user_id' not in cols and 'id' not in cols:
            # try to add a serial primary key; may fail if table already has rows/constraints
            try:
                conn.execute(text('ALTER TABLE users ADD COLUMN user_id SERIAL PRIMARY KEY'))
            except Exception:
                # ignore; primary key addition might fail
                pass
        if to_alter:
            try:
                conn.execute(text(f"ALTER TABLE users {', '.join(to_alter)}"))
            except Exception:
                # best-effort: ignore failures to avoid breaking existing schema
                pass
        # Ensure user_id has a sequence/default and primary key
        try:
            col_def = conn.execute(text("SELECT column_default FROM information_schema.columns WHERE table_name='users' AND column_name='user_id' AND table_schema='public'")).fetchone()
            has_default = bool(col_def and col_def[0])
            if not has_default:
                # create a sequence and set default
                seq_name = 'users_user_id_seq'
                # create sequence if not exists
                try:
                    conn.execute(text(f"CREATE SEQUENCE IF NOT EXISTS {seq_name}"))
                except Exception:
                    pass
                # set sequence to max(user_id) or 1
                try:
                    max_row = conn.execute(text('SELECT MAX(user_id) FROM users')).fetchone()
                    max_id = int(max_row[0]) if max_row and max_row[0] is not None else 0
                except Exception:
                    max_id = 0
                try:
                    conn.execute(text(f"SELECT setval('{seq_name}', :v, true)"), {'v': max_id})
                except Exception:
                    pass
                # fill NULL user_id rows
                try:
                    conn.execute(text(f"UPDATE users SET user_id = nextval('{seq_name}') WHERE user_id IS NULL"))
                except Exception:
                    pass
                # set default
                try:
                    conn.execute(text(f"ALTER TABLE users ALTER COLUMN user_id SET DEFAULT nextval('{seq_name}')"))
                except Exception:
                    pass
            # ensure primary key exists on user_id
            try:
                pk = conn.execute(text("SELECT conname FROM pg_constraint WHERE conrelid = 'public.users'::regclass AND contype = 'p'" )).fetchone()
                if not pk:
                    try:
                        conn.execute(text('ALTER TABLE users ADD PRIMARY KEY (user_id)'))
                    except Exception:
                        pass
            except Exception:
                pass
        except Exception:
            pass


def _hash_password(password: str) -> str:
    if _HAS_PASSLIB:
        return bcrypt.hash(password)
    # fallback: pbkdf2_hmac
    salt = b'movie_recsys_salt_v1'
    dk = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100000)
    return dk.hex()


def _verify_password(password: str, hashed: str) -> bool:
    if _HAS_PASSLIB:
        try:
            return bcrypt.verify(password, hashed)
        except Exception:
            return False
    salt = b'movie_recsys_salt_v1'
    dk = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100000).hex()
    return dk == hashed


def register_user(conn_str: str, email: str, password: str) -> int:
    """Register a new user and return its user_id. Raises on duplicate."""
    init_user_table(conn_str)
    engine = create_engine(conn_str)
    pwd = _hash_password(password)
    with engine.begin() as conn:
        # insert and return id
        res = conn.execute(text("INSERT INTO users (email, password_hash) VALUES (:e, :p) RETURNING user_id"), {'e': email, 'p': pwd})
        row = res.fetchone()
        if row is None:
            raise RuntimeError('failed to create user')
        return int(row[0])


def authenticate_user(conn_str: str, email: str, password: str) -> Optional[int]:
    """Return user_id if credentials ok, else None."""
    engine = create_engine(conn_str)
    with engine.begin() as conn:
        res = conn.execute(text("SELECT user_id, password_hash FROM users WHERE email = :e"), {'e': email})
        row = res.fetchone()
        if row is None:
            return None
        uid, pwd_hash = row[0], row[1]
        if _verify_password(password, pwd_hash):
            return int(uid)
        return None


def build_movie_text(movies: pd.DataFrame, keywords: pd.DataFrame) -> pd.DataFrame:
    keywords_grouped = keywords.groupby('movie_id')['name'].apply(lambda x: ' '.join(x))
    movies = movies.merge(keywords_grouped.rename('keywords_text'), left_on='movie_id', right_index=True, how='left')
    movies['overview'] = movies['overview'].fillna('')
    movies['title'] = movies['title'].fillna('')
    movies['keywords_text'] = movies['keywords_text'].fillna('')
    movies['text'] = movies['title'] + ' ' + movies['overview'] + ' ' + movies['keywords_text']
    movies = movies.reset_index(drop=True)
    return movies


def get_embeddings(movies: pd.DataFrame, model_name: str = 'all-MiniLM-L6-v2', force_recompute: bool = False, force_tfidf: bool = False) -> np.ndarray:
    os.makedirs(os.path.join(DATA_DIR, 'processed'), exist_ok=True)
    if os.path.exists(EMB_PATH) and not force_recompute:
        try:
            return np.load(EMB_PATH)
        except Exception:
            pass

    texts = movies['text'].astype(str).tolist()
    if (not force_tfidf) and _HAS_ST:
        model = SentenceTransformer(model_name)
        emb = model.encode(texts, show_progress_bar=True)
        emb = np.array(emb)
    else:
        # TF-IDF vectors (dense) - faster and lower memory for demo
        vec = TfidfVectorizer(max_features=5000, stop_words='english')
        emb = vec.fit_transform(texts).toarray()
        # save vectorizer optionally
        try:
            import pickle

            with open(VEC_PATH, 'wb') as f:
                pickle.dump(vec, f)
        except Exception:
            pass

    np.save(EMB_PATH, emb)
    return emb


def recommend_similar(movie_id: int, movies: pd.DataFrame, embeddings: np.ndarray, k: int = 10) -> pd.DataFrame:
    if movie_id not in movies['movie_id'].values:
        return pd.DataFrame()
    idx = movies[movies['movie_id'] == movie_id].index[0]
    # compute cosine similarity between the single movie vector and all embeddings
    try:
        sims = cosine_similarity(embeddings[idx:idx+1], embeddings)[0]
    except Exception:
        # fallback: compute full matrix if shapes unexpected
        sim_matrix = cosine_similarity(embeddings)
        sims = sim_matrix[idx]
    scores = list(enumerate(sims))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    # skip self
    scores = [s for s in scores if s[0] != idx][0:k]
    return movies.iloc[[i[0] for i in scores]][['movie_id', 'title']].copy()


def get_user_vector(user_id: int, ratings: pd.DataFrame, movies: pd.DataFrame, embeddings: np.ndarray) -> Optional[np.ndarray]:
    user_movies = ratings[ratings['user_id'] == user_id]
    if user_movies.empty:
        return None
    # join to get indices
    idxs = movies[movies['movie_id'].isin(user_movies['movie_id'])].index
    if len(idxs) == 0:
        return None
    # weight by rating if present
    if 'rating' in user_movies.columns:
        # build mapping movie_id -> rating
        rating_map = user_movies.set_index('movie_id')['rating'].to_dict()
        vecs = []
        weights = []
        for i in idxs:
            mid = int(movies.loc[i, 'movie_id'])
            w = float(rating_map.get(mid, 1.0))
            vecs.append(embeddings[i] * w)
            weights.append(w)
        return np.sum(vecs, axis=0) / (np.sum(weights) + 1e-9)
    else:
        return np.mean(embeddings[idxs], axis=0)


def recommend_user_content(user_id: int, movies: pd.DataFrame, embeddings: np.ndarray, ratings: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    user_vec = get_user_vector(user_id, ratings, movies, embeddings)
    if user_vec is None:
        return pd.DataFrame()
    sims = cosine_similarity([user_vec], embeddings)[0]
    watched = set(ratings[ratings['user_id'] == user_id]['movie_id'].tolist())
    candidates = movies[~movies['movie_id'].isin(watched)].copy()
    candidates['score'] = sims[candidates.index]
    return candidates.sort_values('score', ascending=False).head(k)[['movie_id', 'title', 'score']]


def build_user_item_matrix(ratings: pd.DataFrame) -> Tuple[csr_matrix, Dict[int, int], List[int]]:
    """Build sparse user-item matrix from ratings.

    Returns (matrix, user_id_to_idx, idx_to_movie_id)
    matrix shape: n_users x n_movies
    """
    # get unique users and movies
    unique_users = ratings['user_id'].unique().tolist()
    unique_movies = ratings['movie_id'].unique().tolist()

    user_id_to_idx = {uid: i for i, uid in enumerate(unique_users)}
    movie_id_to_idx = {mid: j for j, mid in enumerate(unique_movies)}
    idx_to_movie_id = unique_movies

    rows = ratings['user_id'].map(user_id_to_idx).to_numpy()
    cols = ratings['movie_id'].map(movie_id_to_idx).to_numpy()
    data = ratings['rating'].to_numpy()

    mat = csr_matrix((data, (rows, cols)), shape=(len(unique_users), len(unique_movies)))
    return mat, user_id_to_idx, idx_to_movie_id


def recommend_user_cf(user_id: int, ratings: pd.DataFrame, movies: pd.DataFrame, user_item_matrix: csr_matrix, user_id_to_idx: Dict[int, int], idx_to_movie_id: List[int], k: int = 10, top_n_neighbors: int = 30) -> pd.DataFrame:
    """User-based CF using nearest neighbors on sparse user-item matrix.

    user_item_matrix: csr_matrix (n_users x n_movies)
    user_id_to_idx: mapping user_id -> row index
    idx_to_movie_id: list mapping column index -> movie_id
    """
    if user_id not in user_id_to_idx:
        return pd.DataFrame()
    user_idx = user_id_to_idx[user_id]
    # fit nearest neighbors on users
    nbrs = NearestNeighbors(n_neighbors=min(top_n_neighbors + 1, user_item_matrix.shape[0]), metric='cosine', algorithm='brute')
    nbrs.fit(user_item_matrix)
    user_vec = user_item_matrix[user_idx]
    distances, indices = nbrs.kneighbors(user_vec, n_neighbors=min(top_n_neighbors + 1, user_item_matrix.shape[0]))
    distances = distances.flatten()
    indices = indices.flatten()
    # exclude self
    mask = indices != user_idx
    neighbor_idxs = indices[mask]
    neighbor_dists = distances[mask]
    # convert distances to similarities
    sims = 1 - neighbor_dists
    if sims.sum() == 0:
        return pd.DataFrame()
    # get neighbor rating rows
    neighbor_matrix = user_item_matrix[neighbor_idxs].toarray()
    # weighted sum
    numer = sims @ neighbor_matrix
    denom = np.sum(sims)
    scores = numer / (denom + 1e-9)

    # watched movie ids
    watched = set(ratings[ratings['user_id'] == user_id]['movie_id'].tolist())

    # build dataframe of movie scores
    movie_ids = idx_to_movie_id
    df = pd.DataFrame({'movie_id': movie_ids, 'score': scores})
    df = df[~df['movie_id'].isin(watched)]
    df = df.sort_values('score', ascending=False).head(k)
    return df.merge(movies[['movie_id', 'title']], on='movie_id', how='left')


def hybrid_recommend(user_id: int, movies: pd.DataFrame, embeddings: np.ndarray, ratings: pd.DataFrame, user_item_matrix: csr_matrix, user_id_to_idx: Dict[int, int], idx_to_movie_id: List[int], alpha: float = 0.7, k: int = 10) -> pd.DataFrame:
    # collaborative score
    cf = recommend_user_cf(user_id, ratings, movies, user_item_matrix, user_id_to_idx, idx_to_movie_id, k=500)
    cf_scores = {r.movie_id: r.score for r in cf.itertuples()}

    # content score
    content = recommend_user_content(user_id, movies, embeddings, ratings, k=500)
    content_scores = {r.movie_id: r.score for r in content.itertuples()}

    # combine
    all_movie_ids = set(list(cf_scores.keys()) + list(content_scores.keys()))
    combined = []
    for mid in all_movie_ids:
        c = cf_scores.get(mid, 0.0)
        t = content_scores.get(mid, 0.0)
        score = alpha * c + (1 - alpha) * t
        combined.append({'movie_id': mid, 'score': score})
    df = pd.DataFrame(combined).sort_values('score', ascending=False).head(k)
    return df.merge(movies[['movie_id', 'title']], on='movie_id', how='left')


def train_test_split_per_user(ratings: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    np.random.seed(seed)
    train_rows = []
    test_rows = []
    for uid, group in ratings.groupby('user_id'):
        n = len(group)
        if n == 1:
            train_rows.append(group.index[0])
            continue
        k = max(1, int(np.floor(test_size * n)))
        idx = group.index.tolist()
        test_idx = list(np.random.choice(idx, size=k, replace=False))
        for i in idx:
            if i in test_idx:
                test_rows.append(i)
            else:
                train_rows.append(i)
    return ratings.loc[train_rows].reset_index(drop=True), ratings.loc[test_rows].reset_index(drop=True)


def train_lightfm(ratings: pd.DataFrame, no_components: int = 30, epochs: int = 10, learning_rate: float = 0.05) -> Optional[object]:

    if not _HAS_LIGHTFM:
        print('LightFM not installed; skipping.')
        return None
    # map ids
    users = ratings['user_id'].unique().tolist()
    movies = ratings['movie_id'].unique().tolist()
    user_map = {u: i for i, u in enumerate(users)}
    item_map = {m: i for i, m in enumerate(movies)}
    rows = ratings['user_id'].map(user_map).to_numpy()
    cols = ratings['movie_id'].map(item_map).to_numpy()
    data = (ratings['rating'] > ratings['rating'].median()).astype(int).to_numpy()
    # build sparse matrix
    from scipy.sparse import coo_matrix
    interactions = coo_matrix((data, (rows, cols)), shape=(len(users), len(movies)))

    model = LightFM(no_components=no_components, learning_rate=learning_rate, loss='warp')
    model.fit(interactions, epochs=epochs, num_threads=4)
    return {'model': model, 'user_map': user_map, 'item_map': item_map, 'users': users, 'movies': movies}


def recommend_lightfm(user_id: int, model_pack: dict, movies: pd.DataFrame, ratings: Optional[pd.DataFrame] = None, k: int = 10) -> pd.DataFrame:
    """Recommend using a LightFM pack. Optionally pass `ratings` to exclude already watched movies."""
    if model_pack is None:
        return pd.DataFrame()
    model = model_pack['model']
    user_map = model_pack['user_map']
    item_map = model_pack['item_map']
    if user_id not in user_map:
        return pd.DataFrame()
    uidx = user_map[user_id]
    n_items = len(model_pack['movies'])
    scores = model.predict(uidx, np.arange(n_items))
    # map back
    item_scores = list(enumerate(scores))
    item_scores = sorted(item_scores, key=lambda x: x[1], reverse=True)

    # build dataframe and filter watched if ratings provided
    movie_ids = [model_pack['movies'][i] for i, _ in item_scores]
    scores_list = [s for i, s in item_scores]
    df = pd.DataFrame({'movie_id': movie_ids, 'score': scores_list})
    if ratings is not None:
        watched = set(ratings[ratings['user_id'] == user_id]['movie_id'].tolist())
        df = df[~df['movie_id'].isin(watched)]
    df = df.head(k)
    return df.merge(movies[['movie_id', 'title']], on='movie_id', how='left')


class SimpleGNN(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=32):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.fc = nn.Sequential(nn.Linear(emb_dim*2, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, user_idx, item_idx):
        u = self.user_emb(user_idx)
        v = self.item_emb(item_idx)
        x = torch.cat([u, v], dim=1)
        return self.fc(x).squeeze(1)


def train_simple_gnn(ratings: pd.DataFrame, epochs: int = 5, emb_dim: int = 32, lr: float = 1e-3) -> Optional[dict]:
    if not _HAS_TORCH:
        print('PyTorch not installed; skipping GNN.')
        return None
    users = ratings['user_id'].unique().tolist()
    movies = ratings['movie_id'].unique().tolist()
    user_map = {u: i for i, u in enumerate(users)}
    item_map = {m: i for i, m in enumerate(movies)}
    # prepare tensors
    uidx = torch.tensor(ratings['user_id'].map(user_map).to_numpy(), dtype=torch.long)
    iidx = torch.tensor(ratings['movie_id'].map(item_map).to_numpy(), dtype=torch.long)
    y = torch.tensor(ratings['rating'].to_numpy(), dtype=torch.float32)

    model = SimpleGNN(len(users), len(movies), emb_dim=emb_dim)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        preds = model(uidx, iidx)
        loss = loss_fn(preds, y)
        loss.backward()
        opt.step()
    return {'model': model, 'user_map': user_map, 'item_map': item_map, 'users': users, 'movies': movies}


def recommend_gnn(user_id: int, model_pack: dict, movies: pd.DataFrame, ratings: Optional[pd.DataFrame] = None, k: int = 10) -> pd.DataFrame:
    """Recommend from simple GNN. Optionally exclude watched using `ratings`."""
    if model_pack is None:
        return pd.DataFrame()
    if not _HAS_TORCH:
        return pd.DataFrame()
    model = model_pack['model']
    user_map = model_pack['user_map']
    if user_id not in user_map:
        return pd.DataFrame()
    uidx = user_map[user_id]
    model.eval()
    with torch.no_grad():
        item_indices = torch.arange(len(model_pack['movies']), dtype=torch.long)
        user_indices = torch.full_like(item_indices, fill_value=uidx)
        scores = model(user_indices, item_indices).numpy()
    item_scores = list(enumerate(scores))
    item_scores = sorted(item_scores, key=lambda x: x[1], reverse=True)
    movie_ids = [model_pack['movies'][i] for i, _ in item_scores]
    scores_list = [s for i, s in item_scores]
    df = pd.DataFrame({'movie_id': movie_ids, 'score': scores_list})
    if ratings is not None:
        watched = set(ratings[ratings['user_id'] == user_id]['movie_id'].tolist())
        df = df[~df['movie_id'].isin(watched)]
    df = df.head(k)
    return df.merge(movies[['movie_id', 'title']], on='movie_id', how='left')


def save_lightfm_pack(model_pack: dict, path: str = None) -> Optional[str]:
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = path or os.path.join(MODELS_DIR, 'lightfm_pack.pkl')
    try:
        with open(path, 'wb') as f:
            pickle.dump(model_pack, f)
        return path
    except Exception as e:
        raise


def load_lightfm_pack(path: str = None) -> Optional[dict]:
    path = path or os.path.join(MODELS_DIR, 'lightfm_pack.pkl')
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def save_gnn_pack(model_pack: dict, path_prefix: str = None) -> Optional[str]:
    """Save GNN model state and metadata. path_prefix is a directory+prefix."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    path_prefix = path_prefix or os.path.join(MODELS_DIR, 'gnn_pack')
    # save state_dict
    if model_pack is None:
        return None
    model = model_pack.get('model')
    user_map = model_pack.get('user_map')
    item_map = model_pack.get('item_map')
    meta = {'users': model_pack.get('users'), 'movies': model_pack.get('movies'), 'user_map': user_map, 'item_map': item_map}
    state_path = f'{path_prefix}_state.pth'
    meta_path = f'{path_prefix}_meta.pkl'
    try:
        if _HAS_TORCH:
            import torch
            torch.save(model.state_dict(), state_path)
        with open(meta_path, 'wb') as f:
            pickle.dump(meta, f)
        return path_prefix
    except Exception:
        return None


def load_gnn_pack(path_prefix: str = None) -> Optional[dict]:
    path_prefix = path_prefix or os.path.join(MODELS_DIR, 'gnn_pack')
    state_path = f'{path_prefix}_state.pth'
    meta_path = f'{path_prefix}_meta.pkl'
    try:
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
    except Exception:
        return None
    try:
        import torch
        # reconstruct model
        users = meta.get('users') or []
        movies = meta.get('movies') or []
        n_users = len(users)
        n_items = len(movies)
        model = SimpleGNN(n_users, n_items)
        model.load_state_dict(torch.load(state_path, map_location='cpu'))
        return {'model': model, 'user_map': meta.get('user_map'), 'item_map': meta.get('item_map'), 'users': users, 'movies': movies}
    except Exception:
        return None


def precision_recall_f1_at_k(recommender_func, users: List[int], k: int, test_items_map: Optional[Dict[int, List[int]]] = None, *args, **kwargs) -> Dict[str, float]:
    """Compute precision/recall/f1@k for a recommender function.

    recommender_func: callable(user_id, *args, **kwargs) -> DataFrame with 'movie_id'
    users: list of user ids to evaluate
    k: cutoff
    test_items_map: mapping user_id -> list of ground-truth movie_ids
    Additional args/kwargs are forwarded to recommender_func (but do not include test_items_map)
    """
    if test_items_map is None:
        test_items_map = {}
    precisions = []
    recalls = []
    f1s = []
    for u in users:
        recs = recommender_func(u, *args, **kwargs)
        if isinstance(recs, pd.DataFrame) and 'movie_id' in recs.columns:
            rec_list = recs['movie_id'].tolist()
        else:
            rec_list = []
        test_items = test_items_map.get(u, [])
        if not test_items:
            continue
        tp = len(set(rec_list[:k]) & set(test_items))
        prec = tp / k
        rec = tp / len(test_items)
        if prec + rec == 0:
            f1 = 0.0
        else:
            f1 = 2 * prec * rec / (prec + rec)
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
    if not precisions:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    return {'precision': float(np.mean(precisions)), 'recall': float(np.mean(recalls)), 'f1': float(np.mean(f1s))}
