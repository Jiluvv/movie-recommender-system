import streamlit as st
import numpy as np
import os
from recsys import (
    load_data_from_db,
    build_movie_text,
    get_embeddings,
    recommend_similar,
    recommend_user_content,
    build_user_item_matrix,
    recommend_user_cf,
    hybrid_recommend,
    register_user,
    authenticate_user,
    train_lightfm,
    recommend_lightfm,
    train_simple_gnn,
    recommend_gnn,
    load_lightfm_pack,
    load_gnn_pack,
)


st.set_page_config(page_title='Movie Recommender', layout='wide')
st.title('Movie Recommender Playground')

# Sidebar: DB connection and auth
conn_str = st.sidebar.text_input('Postgres connection string', 'postgresql+psycopg2://hongrmuckaev:postgres@localhost:5432/movie_database')

st.sidebar.markdown('---')
st.sidebar.header('Account')
if 'user_id' not in st.session_state:
    st.session_state['user_id'] = None

auth_tab = st.sidebar.radio('Auth action', ['Login', 'Register', 'Anonymous'])
if auth_tab == 'Register':
    r_email = st.sidebar.text_input('Email')
    r_pwd = st.sidebar.text_input('Password', type='password')
    if st.sidebar.button('Register'):
        if not r_email or not r_pwd:
            st.sidebar.error('Please provide email and password')
        else:
            try:
                uid = register_user(conn_str, r_email, r_pwd)
                st.sidebar.success(f'Registered (id={uid}). You can now login.')
            except Exception as e:
                # likely duplicate or DB error
                st.sidebar.error(f'Registration failed: {e}')
elif auth_tab == 'Login':
    l_email = st.sidebar.text_input('Email (login)')
    l_pwd = st.sidebar.text_input('Password (login)', type='password')
    if st.sidebar.button('Login'):
        if not l_email or not l_pwd:
            st.sidebar.error('Please provide email and password')
        else:
            try:
                uid = authenticate_user(conn_str, l_email, l_pwd)
                if uid is None:
                    st.sidebar.error('Invalid credentials')
                else:
                    st.session_state['user_id'] = uid
                    st.sidebar.success(f'Logged in as user {uid}')
            except Exception as e:
                st.sidebar.error(f'Auth error: {e}')
else:
    st.sidebar.info('Browsing as anonymous user')

# show logout button when logged in
if st.session_state.get('user_id') is not None:
    if st.sidebar.button('Log out'):
        st.session_state['user_id'] = None
        st.sidebar.success('Logged out')


@st.cache_resource
def load_all(conn_str_local: str):
    movies, ratings, keywords = load_data_from_db(conn_str_local)
    movies = build_movie_text(movies, keywords)
    embeddings = get_embeddings(movies, force_tfidf=True)
    user_item_mat, user_id_to_idx, idx_to_movie_id = build_user_item_matrix(ratings)
    return movies, ratings, embeddings, user_item_mat, user_id_to_idx, idx_to_movie_id


if 'loaded' not in st.session_state:
    st.session_state['loaded'] = False

if not st.session_state['loaded']:
    with st.spinner('Loading data (TF-IDF fallback)...'):
        try:
            movies, ratings, embeddings, user_item_mat, user_id_to_idx, idx_to_movie_id = load_all(conn_str)
            st.session_state['movies'] = movies
            st.session_state['ratings'] = ratings
            st.session_state['embeddings'] = embeddings
            st.session_state['user_item_mat'] = user_item_mat
            st.session_state['user_id_to_idx'] = user_id_to_idx
            st.session_state['idx_to_movie_id'] = idx_to_movie_id
            st.session_state['loaded'] = True
            st.success('Data loaded')
        except Exception as e:
            st.session_state['loaded'] = False
            st.error(f'Failed to load data: {e}')


if st.session_state['loaded']:
    movies = st.session_state['movies']
    ratings = st.session_state['ratings']
    embeddings = st.session_state['embeddings']
    user_item_mat = st.session_state['user_item_mat']
    user_id_to_idx = st.session_state['user_id_to_idx']
    idx_to_movie_id = st.session_state['idx_to_movie_id']

    # Model packs stored in session_state
    if 'lightfm_pack' not in st.session_state:
        st.session_state['lightfm_pack'] = load_lightfm_pack()
    if 'gnn_pack' not in st.session_state:
        st.session_state['gnn_pack'] = load_gnn_pack()

    # attempt to load persisted models from disk
    model_dir = os.path.join('data', 'processed', 'models')
    lf_path = os.path.join(model_dir, 'lightfm_pack.pkl')
    gnn_prefix = os.path.join(model_dir, 'gnn_pack')
    if st.session_state['lightfm_pack'] is None:
        try:
            from recsys import load_lightfm_pack
            pack = load_lightfm_pack(lf_path)
            if pack is not None:
                st.session_state['lightfm_pack'] = pack
                st.info('Loaded LightFM model from disk')
        except Exception:
            pass
    if st.session_state['gnn_pack'] is None:
        try:
            from recsys import load_gnn_pack
            gpack = load_gnn_pack(gnn_prefix)
            if gpack is not None:
                st.session_state['gnn_pack'] = gpack
                st.info('Loaded GNN model from disk')
        except Exception:
            pass

    # Left column: model info
    col1, col2 = st.columns([1, 2])
    with col1:
        st.header('Models')
        st.markdown('Предобученные модели загружены с диска.')
        st.markdown('LightFM status:')
        st.write('Loaded' if st.session_state['lightfm_pack'] is not None else 'Not found')
        st.markdown('GNN status:')
        st.write('Loaded' if st.session_state['gnn_pack'] is not None else 'Not found')

    # Right column: recommenders and interaction
    with col2:
        st.header('Get Recommendations')

        st.subheader('Item-to-item (content similarity)')
        top_n = min(500, len(movies))
        popular_titles = movies.sort_values('popularity', ascending=False).head(top_n)['title'].tolist()
        movie_search = st.text_input('Search movie title (or pick from popular list)', key='search_box')
        movie_choice = None
        if movie_search:
            matches = movies[movies['title'].str.contains(movie_search, case=False, na=False)]
            if not matches.empty:
                movie_choice = matches['title'].iloc[0]
            else:
                st.info('No match found for search; pick from popular list')
        if movie_choice is None:
            movie_choice = st.selectbox('Pick a movie', popular_titles, key='popular_select')
        movie_row = movies[movies['title'] == movie_choice]
        if not movie_row.empty:
            movie_id = int(movie_row['movie_id'].iloc[0])
            if st.button('Recommend similar', key='btn_sim'):
                try:
                    res = recommend_similar(movie_id, movies, embeddings, k=10)
                    st.table(res)
                except Exception as e:
                    st.error(f'Error recommending similar: {e}')

        st.subheader('User recommendations')
        # prefer logged-in user if any
        if st.session_state.get('user_id'):
            selected_uid = st.session_state['user_id']
            st.info(f'Using logged in user id: {selected_uid}')
        else:
            min_uid = int(ratings['user_id'].min())
            max_uid = int(ratings['user_id'].max())
            selected_uid = st.number_input('User id (manual)', min_value=min_uid, max_value=max_uid, value=min_uid)

        model_choice = st.selectbox('Model', ['content', 'collaborative', 'hybrid', 'lightfm', 'gnn', 'popularity'])
        if st.button('Recommend for user', key='recommend_user'):
            if model_choice == 'content':
                df = recommend_user_content(selected_uid, movies, embeddings, ratings, k=10)
                st.table(df)
            elif model_choice == 'collaborative':
                try:
                    df = recommend_user_cf(selected_uid, ratings, movies, user_item_mat, user_id_to_idx, idx_to_movie_id, k=10)
                    st.table(df)
                except Exception as e:
                    st.error(f'CF error: {e}')
            elif model_choice == 'hybrid':
                try:
                    df = hybrid_recommend(selected_uid, movies, embeddings, ratings, user_item_mat, user_id_to_idx, idx_to_movie_id, alpha=0.7, k=10)
                    st.table(df)
                except Exception as e:
                    st.error(f'Hybrid error: {e}')
            elif model_choice == 'lightfm':
                pack = st.session_state.get('lightfm_pack')
                if pack is None:
                    st.warning('LightFM not trained in this session. Train it from the left panel first.')
                else:
                    try:
                        df = recommend_lightfm(selected_uid, pack, movies, ratings=ratings, k=10)
                        st.table(df)
                    except Exception as e:
                        st.error(f'LightFM recommend error: {e}')
            elif model_choice == 'gnn':
                gpack = st.session_state.get('gnn_pack')
                if gpack is None:
                    st.warning('GNN not trained in this session. Train it from the left panel first.')
                else:
                    try:
                        df = recommend_gnn(selected_uid, gpack, movies, ratings=ratings, k=10)
                        st.table(df)
                    except Exception as e:
                        st.error(f'GNN recommend error: {e}')
            else:
                # popularity
                st.table(movies.sort_values('popularity', ascending=False).head(10)[['movie_id', 'title', 'popularity']])

else:
    st.info('Please load data by entering valid Postgres connection string in the sidebar')
