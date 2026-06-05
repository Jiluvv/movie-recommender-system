import ast
import os
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
import numpy as np


DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')


def _safe_literal_eval(val: Any) -> Any:
	"""Safely evaluate strings that represent Python literals (lists/dicts).

	Returns empty list for NaN/empty strings. If evaluation fails returns the
	original value.
	"""
	if pd.isna(val):
		return []
	if isinstance(val, (list, dict)):
		return val
	if not isinstance(val, str):
		return val
	s = val.strip()
	if s == '':
		return []
	try:
		return ast.literal_eval(s)
	except Exception:
		# fallback: try JSON-like conversion
		try:
			import json

			return json.loads(s)
		except Exception:
			return val


def read_movies_metadata(path: Optional[str] = None, nrows: Optional[int] = None) -> pd.DataFrame:
	"""Read and lightly clean `movies_metadata.csv`.

	- parses numeric fields
	- coerces `id` to integer (drops rows where that fails)
	- parses JSON-like columns: genres, production_companies, production_countries, spoken_languages, belongs_to_collection
	- converts release_date to datetime where possible

	Args:
		path: optional path to CSV (defaults to data/movies_metadata.csv)
		nrows: number of rows to read (useful for quick tests)
	"""
	if path is None:
		path = os.path.join(DATA_DIR, 'movies_metadata.csv')

	df = pd.read_csv(path, low_memory=False, nrows=nrows)

	# coerce id to numeric - TMDB id should be integer
	df['id'] = pd.to_numeric(df['id'], errors='coerce')
	df = df.dropna(subset=['id'])
	df['id'] = df['id'].astype(int)

	# numeric conversions
	for col in ['budget', 'revenue', 'popularity', 'runtime', 'vote_average', 'vote_count']:
		if col in df.columns:
			df[col] = pd.to_numeric(df[col], errors='coerce')

	# parse release_date
	if 'release_date' in df.columns:
		df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')

	# parse JSON-like columns into python objects
	json_cols = [
		'genres',
		'production_companies',
		'production_countries',
		'spoken_languages',
		'belongs_to_collection',
	]
	for col in json_cols:
		if col in df.columns:
			df[col + '_parsed'] = df[col].apply(_safe_literal_eval)

	# normalize genres to a simple list of names (if possible)
	def _extract_names(obj: Any) -> List[str]:
		if isinstance(obj, list):
			names = []
			for item in obj:
				if isinstance(item, dict) and 'name' in item:
					names.append(item['name'])
			return names
		return []

	if 'genres_parsed' in df.columns:
		df['genres_list'] = df['genres_parsed'].apply(_extract_names)

	return df


def read_keywords(path: Optional[str] = None) -> pd.DataFrame:
	"""Read `keywords.csv` and parse keywords into list of names.

	Returns dataframe with id (int) and keywords_list (List[str]).
	"""
	if path is None:
		path = os.path.join(DATA_DIR, 'keywords.csv')

	df = pd.read_csv(path)
	df['id'] = pd.to_numeric(df['id'], errors='coerce')
	df = df.dropna(subset=['id'])
	df['id'] = df['id'].astype(int)

	def _kw_names(val: Any) -> List[str]:
		parsed = _safe_literal_eval(val)
		if isinstance(parsed, list):
			return [x.get('name') for x in parsed if isinstance(x, dict) and 'name' in x]
		return []

	df['keywords_list'] = df['keywords'].apply(_kw_names)
	return df[['id', 'keywords_list']]


def read_credits(path: Optional[str] = None) -> pd.DataFrame:
	"""Read `credits.csv` and parse cast/crew columns.

	Produces columns: id(int), title (if present), cast_list (names), crew_list (dicts), directors (list of names)
	"""
	if path is None:
		path = os.path.join(DATA_DIR, 'credits.csv')

	df = pd.read_csv(path)
	# attempt to find id column
	id_cols = [c for c in df.columns if 'id' == c or c.lower() == 'movie_id' or c.lower() == 'movieid']
	if 'id' not in df.columns and id_cols:
		df = df.rename(columns={id_cols[0]: 'id'})

	if 'id' in df.columns:
		df['id'] = pd.to_numeric(df['id'], errors='coerce')
		df = df.dropna(subset=['id'])
		df['id'] = df['id'].astype(int)

	# parse cast and crew
	if 'cast' in df.columns:
		df['cast_parsed'] = df['cast'].apply(_safe_literal_eval)
		df['cast_list'] = df['cast_parsed'].apply(lambda arr: [x.get('name') for x in arr if isinstance(x, dict) and 'name' in x])

	if 'crew' in df.columns:
		df['crew_parsed'] = df['crew'].apply(_safe_literal_eval)
		# extract directors
		def _directors(arr: Any) -> List[str]:
			if not isinstance(arr, list):
				return []
			return [m.get('name') for m in arr if isinstance(m, dict) and m.get('job') == 'Director' and 'name' in m]

		df['directors'] = df['crew_parsed'].apply(_directors)

	return df


def read_ratings(path: Optional[str] = None, nrows: Optional[int] = None) -> pd.DataFrame:
	"""Read ratings.csv (or ratings_small.csv) and parse types.

	Converts timestamp to datetime.
	"""
	if path is None:
		path = os.path.join(DATA_DIR, 'ratings.csv')

	df = pd.read_csv(path, nrows=nrows)
	# typify columns commonly present
	for col in ['userId', 'movieId', 'rating']:
		if col in df.columns:
			df[col] = pd.to_numeric(df[col], errors='coerce')

	if 'timestamp' in df.columns:
		try:
			df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s', errors='coerce')
		except Exception:
			df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

	return df


def read_links(path: Optional[str] = None) -> pd.DataFrame:
	"""Read links.csv which maps movieId to imdb/tmdb ids."""
	if path is None:
		path = os.path.join(DATA_DIR, 'links.csv')
	df = pd.read_csv(path)
	if 'movieId' in df.columns:
		df['movieId'] = pd.to_numeric(df['movieId'], errors='coerce')
	if 'tmdbId' in df.columns:
		df['tmdbId'] = pd.to_numeric(df['tmdbId'], errors='coerce')
	return df


def read_links_small(path: Optional[str] = None) -> pd.DataFrame:
	"""Read the smaller links file (links_small.csv) if present."""
	if path is None:
		path = os.path.join(DATA_DIR, 'links_small.csv')
	return read_links(path=path)


def read_ratings_small(path: Optional[str] = None) -> pd.DataFrame:
	"""Read `ratings_small.csv` which is a smaller sample of ratings."""
	if path is None:
		path = os.path.join(DATA_DIR, 'ratings_small.csv')
	return read_ratings(path=path)


def process_ratings_chunked(path: Optional[str] = None, outpath: Optional[str] = None, chunk_size: int = 100000):
	"""Process a large ratings file in chunks and write a cleaned CSV to outpath.

	This avoids loading the entire file into memory. It will coerce types and
	convert timestamp to datetime. If outpath is None, writes to
	data/processed/ratings.csv
	"""
	if path is None:
		path = os.path.join(DATA_DIR, 'ratings.csv')
	if outpath is None:
		outdir = os.path.join(DATA_DIR, 'processed')
		os.makedirs(outdir, exist_ok=True)
		outpath = os.path.join(outdir, 'ratings.csv')

	first = True
	for chunk in pd.read_csv(path, chunksize=chunk_size):
		# apply same conversions as read_ratings
		for col in ['userId', 'movieId', 'rating']:
			if col in chunk.columns:
				chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
		if 'timestamp' in chunk.columns:
			try:
				chunk['timestamp'] = pd.to_datetime(chunk['timestamp'], unit='s', errors='coerce')
			except Exception:
				chunk['timestamp'] = pd.to_datetime(chunk['timestamp'], errors='coerce')

		# append to outpath
		chunk.to_csv(outpath, mode='a', header=first, index=False)
		first = False


def process_all(sample: bool = True, ratings_chunk_size: int = 100000) -> Dict[str, str]:
	"""Process all dataset files and save cleaned outputs to data/processed.

	Args:
		sample: if True, use nrows small reads for heavy files; if False, process full files (ratings chunked)
		ratings_chunk_size: chunk size to use when processing the full ratings file

	Returns dict of {name: outpath}
	"""
	out = {}
	os.makedirs(os.path.join(DATA_DIR, 'processed'), exist_ok=True)

	# movies (small sample or full)
	movies = read_movies_metadata(nrows=5 if sample else None)
	out['movies'] = save_processed(movies, 'movies_processed.csv')

	# keywords
	keywords = read_keywords()
	out['keywords'] = save_processed(keywords, 'keywords_processed.csv')

	# credits
	credits = read_credits()
	out['credits'] = save_processed(credits, 'credits_processed.csv')

	# links and links_small
	links = read_links()
	out['links'] = save_processed(links, 'links_processed.csv')
	# links_small may not exist; attempt read
	try:
		links_small = read_links_small()
		out['links_small'] = save_processed(links_small, 'links_small_processed.csv')
	except Exception:
		out['links_small'] = 'not found'

	# ratings_small
	try:
		ratings_small = read_ratings_small()
		out['ratings_small'] = save_processed(ratings_small, 'ratings_small_processed.csv')
	except Exception:
		out['ratings_small'] = 'not found'

	# ratings (full): if sample True, just save nrows sample else process chunked
	if sample:
		try:
			ratings_sample = read_ratings(nrows=10000)
			out['ratings'] = save_processed(ratings_sample, 'ratings_sample_processed.csv')
		except Exception:
			out['ratings'] = 'error'
	else:
		try:
			process_ratings_chunked(chunk_size=ratings_chunk_size)
			out['ratings'] = os.path.join(DATA_DIR, 'processed', 'ratings.csv')
		except Exception:
			out['ratings'] = 'error'

	return out


def save_processed(df: pd.DataFrame, filename: str) -> str:
	"""Save processed dataframe to data/processed/<filename>.csv and return path."""
	outdir = os.path.join(DATA_DIR, 'processed')
	os.makedirs(outdir, exist_ok=True)
	outpath = os.path.join(outdir, filename)
	df.to_csv(outpath, index=False)
	return outpath


# -----------------------------
# Postgres load utilities
# -----------------------------


def create_engine_from_connstr(conn_str: str) -> Engine:
	"""Create SQLAlchemy engine from a connection string.

	Example conn_str: 'postgresql+psycopg2://user:pass@host:port/dbname'
	"""
	return create_engine(conn_str)


def _to_py(val: Any) -> Any:
	"""Convert pandas/numpy scalar values to native Python types and map NaN to None."""
	if pd.isna(val):
		return None
	# numpy/pandas scalars have .item()
	if hasattr(val, 'item'):
		try:
			return val.item()
		except Exception:
			pass
	# ensure numpy types are converted
	if isinstance(val, (np.integer,)):
		return int(val)
	if isinstance(val, (np.floating,)):
		return float(val)
	return val


def _get_existing_ids(conn, table: str, id_col: str, name_col: str, names: List[str]) -> Dict[str, int]:
	if not names:
		return {}
	sql = text(f"SELECT {id_col}, {name_col} FROM {table} WHERE {name_col} = ANY(:names)")
	res = conn.execute(sql, {"names": names}).fetchall()
	return {r[1]: r[0] for r in res}


def push_movies(engine: Engine, movies_df: pd.DataFrame, batch_size: int = 1000):
	cols = ['movie_id', 'title', 'overview', 'release_date', 'runtime', 'popularity', 'vote_average', 'vote_count']
	insert_sql = text(
		"""
		INSERT INTO movies (movie_id, title, overview, release_date, runtime, popularity, vote_average, vote_count)
		VALUES (:movie_id, :title, :overview, :release_date, :runtime, :popularity, :vote_average, :vote_count)
		ON CONFLICT (movie_id) DO UPDATE SET
			title = EXCLUDED.title,
			overview = EXCLUDED.overview,
			release_date = EXCLUDED.release_date,
			runtime = EXCLUDED.runtime,
			popularity = EXCLUDED.popularity,
			vote_average = EXCLUDED.vote_average,
			vote_count = EXCLUDED.vote_count
		"""
	)
	records = []
	for _, r in movies_df.iterrows():
		mid = int(r['id']) if 'id' in r and not pd.isna(r['id']) else None
		if mid is None:
			continue
		records.append(
			{
				'movie_id': _to_py(mid),
				'title': _to_py(r.get('title')),
				'overview': _to_py(r.get('overview')),
				'release_date': _to_py(None if pd.isna(r.get('release_date')) else r.get('release_date')),
				'runtime': _to_py(None if pd.isna(r.get('runtime')) else float(r.get('runtime'))),
				'popularity': _to_py(None if pd.isna(r.get('popularity')) else float(r.get('popularity'))),
				'vote_average': _to_py(None if pd.isna(r.get('vote_average')) else float(r.get('vote_average'))),
				'vote_count': _to_py(None if pd.isna(r.get('vote_count')) else int(r.get('vote_count'))),
			}
		)
		if len(records) >= batch_size:
			with engine.begin() as conn:
				conn.execute(insert_sql, records)
			records = []
	if records:
		with engine.begin() as conn:
			conn.execute(insert_sql, records)


def push_links(engine: Engine, links_df: pd.DataFrame, batch_size: int = 1000):
	# We will store rows where tmdbId exists and use tmdbId as movie_id
	insert_sql = text(
		"INSERT INTO links (movie_id, imdb_id, tmdb_id) VALUES (:movie_id, :imdb_id, :tmdb_id) ON CONFLICT (movie_id) DO NOTHING"
	)
	# fetch existing movie ids to avoid FK violations
	with engine.begin() as conn:
		existing = conn.execute(text('SELECT movie_id FROM movies')).fetchall()
	existing_ids = set(int(r[0]) for r in existing)

	records = []
	for _, r in links_df.iterrows():
		tmdb = r.get('tmdbId') if 'tmdbId' in r else r.get('tmdb_id')
		if pd.isna(tmdb):
			continue
		try:
			movie_id = int(tmdb)
		except Exception:
			continue
		if movie_id not in existing_ids:
			# skip links for movies not present in movies table
			continue
		records.append({'movie_id': _to_py(movie_id), 'imdb_id': _to_py(r.get('imdbId')), 'tmdb_id': _to_py(movie_id)})
		if len(records) >= batch_size:
			with engine.begin() as conn:
				conn.execute(insert_sql, records)
			records = []
	if records:
		with engine.begin() as conn:
			conn.execute(insert_sql, records)


def push_users(conn, user_ids: List[int]):
	# conn is SQLAlchemy connection
	insert_sql = text("INSERT INTO users (user_id) VALUES (:user_id) ON CONFLICT (user_id) DO NOTHING")
	records = [{'user_id': _to_py(int(u))} for u in set([int(u) for u in user_ids if not pd.isna(u)])]
	if not records:
		return
	# chunk
	chunk = []
	for r in records:
		chunk.append(r)
		if len(chunk) >= 1000:
			conn.execute(insert_sql, chunk)
			chunk = []
	if chunk:
		conn.execute(insert_sql, chunk)


def push_ratings(engine: Engine, ratings_df: pd.DataFrame, links_df: pd.DataFrame, batch_size: int = 1000):
	# Map ratings.movieId (MovieLens id) -> tmdbId using links_df
	ml_to_tmdb = {}
	if 'movieId' in links_df.columns and 'tmdbId' in links_df.columns:
		for _, r in links_df.iterrows():
			if not pd.isna(r.get('movieId')) and not pd.isna(r.get('tmdbId')):
				try:
					ml = int(r.get('movieId'))
					tm = int(r.get('tmdbId'))
					ml_to_tmdb[ml] = tm
				except Exception:
					continue

	# Ensure we only keep mappings where tmdb exists in movies table to avoid FK errors
	with engine.begin() as conn:
		existing = conn.execute(text('SELECT movie_id FROM movies')).fetchall()
	existing_ids = set(int(r[0]) for r in existing)
	# filter ml_to_tmdb in-place
	ml_to_tmdb = {ml: tm for ml, tm in ml_to_tmdb.items() if tm in existing_ids}

	# prepare user insert and rating insert
	insert_ratings_sql = text(
		"INSERT INTO ratings (user_id, movie_id, rating, timestamp) VALUES (:user_id, :movie_id, :rating, :timestamp) ON CONFLICT (user_id, movie_id) DO UPDATE SET rating = EXCLUDED.rating, timestamp = EXCLUDED.timestamp"
	)
	# create users first
	unique_users = ratings_df['userId'].dropna().unique().tolist() if 'userId' in ratings_df.columns else []
	with engine.begin() as conn:
		push_users(conn, unique_users)

	records = []
	for _, r in ratings_df.iterrows():
		mlid = r.get('movieId')
		if pd.isna(mlid):
			continue
		try:
			mlid = int(mlid)
		except Exception:
			continue
		if mlid not in ml_to_tmdb:
			# skip ratings without a tmdb mapping
			continue
		movie_id = ml_to_tmdb[mlid]
		try:
			user_id = int(r.get('userId'))
		except Exception:
			continue
		rating_val = None if pd.isna(r.get('rating')) else float(r.get('rating'))
		ts = r.get('timestamp')
		if pd.isna(ts):
			ts = None
		else:
			try:
				ts = pd.to_datetime(ts)
			except Exception:
				ts = None

		records.append({'user_id': _to_py(user_id), 'movie_id': _to_py(int(movie_id)), 'rating': _to_py(rating_val), 'timestamp': _to_py(ts)})
		if len(records) >= batch_size:
			with engine.begin() as conn:
				conn.execute(insert_ratings_sql, records)
			records = []
	if records:
		with engine.begin() as conn:
			conn.execute(insert_ratings_sql, records)


def push_ratings_chunked(engine: Engine, ratings_path: Optional[str] = None, links_df: Optional[pd.DataFrame] = None, chunk_size: int = 100000, batch_size: int = 1000):
	"""Read ratings CSV in chunks and push to Postgres without loading whole file.

	- ratings_path: path to ratings.csv (defaults to data/ratings.csv)
	- links_df: dataframe mapping movieId -> tmdbId (if None, read links from data)
	"""
	if ratings_path is None:
		ratings_path = os.path.join(DATA_DIR, 'ratings.csv')
	if links_df is None:
		links_df = read_links()

	# build mapping ml -> tmdb
	ml_to_tmdb = {}
	if 'movieId' in links_df.columns and 'tmdbId' in links_df.columns:
		for _, r in links_df.iterrows():
			if not pd.isna(r.get('movieId')) and not pd.isna(r.get('tmdbId')):
				try:
					ml = int(r.get('movieId'))
					tm = int(r.get('tmdbId'))
					ml_to_tmdb[ml] = tm
				except Exception:
					continue
	# ensure tmdb exists in movies table
	with engine.begin() as conn:
		existing = conn.execute(text('SELECT movie_id FROM movies')).fetchall()
	existing_ids = set(int(r[0]) for r in existing)
	ml_to_tmdb = {ml: tm for ml, tm in ml_to_tmdb.items() if tm in existing_ids}

	insert_ratings_sql = text(
		"INSERT INTO ratings (user_id, movie_id, rating, timestamp) VALUES (:user_id, :movie_id, :rating, :timestamp) ON CONFLICT (user_id, movie_id) DO UPDATE SET rating = EXCLUDED.rating, timestamp = EXCLUDED.timestamp"
	)

	# process in chunks
	for chunk in pd.read_csv(ratings_path, chunksize=chunk_size):
		# coerce
		for col in ['userId', 'movieId', 'rating']:
			if col in chunk.columns:
				chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
		if 'timestamp' in chunk.columns:
			try:
				chunk['timestamp'] = pd.to_datetime(chunk['timestamp'], unit='s', errors='coerce')
			except Exception:
				chunk['timestamp'] = pd.to_datetime(chunk['timestamp'], errors='coerce')

		# push users for this chunk
		unique_users = chunk['userId'].dropna().unique().tolist() if 'userId' in chunk.columns else []
		with engine.begin() as conn:
			push_users(conn, unique_users)

		records = []
		for _, r in chunk.iterrows():
			mlid = r.get('movieId')
			if pd.isna(mlid):
				continue
			try:
				mlid = int(mlid)
			except Exception:
				continue
			if mlid not in ml_to_tmdb:
				continue
			movie_id = ml_to_tmdb[mlid]
			try:
				user_id = int(r.get('userId'))
			except Exception:
				continue
			rating_val = None if pd.isna(r.get('rating')) else float(r.get('rating'))
			ts = r.get('timestamp')
			if pd.isna(ts):
				ts = None

			records.append({'user_id': _to_py(user_id), 'movie_id': _to_py(int(movie_id)), 'rating': _to_py(rating_val), 'timestamp': _to_py(ts)})
			if len(records) >= batch_size:
				with engine.begin() as conn:
					conn.execute(insert_ratings_sql, records)
				records = []
		if records:
			with engine.begin() as conn:
				conn.execute(insert_ratings_sql, records)


def _get_or_create_by_name(conn, table: str, id_col: str, name_col: str, name: str, cache: Dict[str, int]) -> Optional[int]:
	if not name:
		return None
	if name in cache:
		return cache[name]
	# check
	sel = text(f"SELECT {id_col} FROM {table} WHERE {name_col} = :name LIMIT 1")
	res = conn.execute(sel, {'name': name}).fetchone()
	if res:
		cache[name] = int(res[0])
		return cache[name]
	# Try to insert using an explicit id to avoid failing when no default is defined
	next_id_sql = text(f"SELECT COALESCE(MAX({id_col}), 0) + 1 FROM {table}")
	next_id = conn.execute(next_id_sql).scalar()
	# Attempt insert with explicit id; do not assume a unique constraint on name exists
	ins2 = text(f"INSERT INTO {table} ({id_col}, {name_col}) VALUES (:id, :name) RETURNING {id_col}")
	try:
		res3 = conn.execute(ins2, {'id': int(next_id), 'name': name}).fetchone()
		if res3:
			cache[name] = int(res3[0])
			return cache[name]
	except IntegrityError:
		# If inserting with explicit id failed (concurrent insert or PK issue), try selecting by name
		res4 = conn.execute(sel, {'name': name}).fetchone()
		if res4:
			cache[name] = int(res4[0])
			return cache[name]
	# as a last resort, try selecting by name
	res4 = conn.execute(sel, {'name': name}).fetchone()
	if res4:
		cache[name] = int(res4[0])
		return cache[name]
	return None


def push_genres_and_mappings(engine: Engine, movies_df: pd.DataFrame):
	# collect unique genre names
	all_genres = set()
	if 'genres_list' in movies_df.columns:
		for gl in movies_df['genres_list'].dropna():
			if isinstance(gl, list):
				for g in gl:
					all_genres.add(g)

	with engine.begin() as conn:
		# insert or get genres using helper
		name_to_id = {}
		for g in all_genres:
			if not g:
				continue
			gid = _get_or_create_by_name(conn, 'genres', 'genre_id', 'name', g, name_to_id)
			if gid:
				name_to_id[g] = gid

		# insert movie_genres
		mg_ins = text("INSERT INTO movie_genres (movie_id, genre_id) VALUES (:movie_id, :genre_id) ON CONFLICT DO NOTHING")
		records = []
		for _, row in movies_df.iterrows():
			mid = int(row['id']) if 'id' in row and not pd.isna(row['id']) else None
			if mid is None:
				continue
			gl = row.get('genres_list')
			if not isinstance(gl, list):
				continue
			for g in gl:
				gid = name_to_id.get(g)
				if gid:
					records.append({'movie_id': mid, 'genre_id': int(gid)})
				if len(records) >= 1000:
					conn.execute(mg_ins, records)
					records = []
		if records:
			conn.execute(mg_ins, records)


def push_keywords_and_mappings(engine: Engine, keywords_df: pd.DataFrame):
	# keywords_df: columns id (movie tmdb id) and keywords_list
	# collect unique keywords
	all_keywords = set()
	for kws in keywords_df['keywords_list'].dropna():
		if isinstance(kws, list):
			for k in kws:
				all_keywords.add(k)

	with engine.begin() as conn:
		name_to_id = {}
		for k in all_keywords:
			if not k:
				continue
			kid = _get_or_create_by_name(conn, 'keywords', 'keyword_id', 'name', k, name_to_id)
			if kid:
				name_to_id[k] = kid

		# insert movie_keywords
		mk_ins = text("INSERT INTO movie_keywords (movie_id, keyword_id) VALUES (:movie_id, :keyword_id) ON CONFLICT DO NOTHING")
		records = []
		for _, row in keywords_df.iterrows():
			mid = int(row['id']) if 'id' in row and not pd.isna(row['id']) else None
			if mid is None:
				continue
			kws = row.get('keywords_list')
			if not isinstance(kws, list):
				continue
			for k in kws:
				kid = name_to_id.get(k)
				if kid:
					records.append({'movie_id': mid, 'keyword_id': int(kid)})
				if len(records) >= 1000:
					conn.execute(mk_ins, records)
					records = []
		if records:
			conn.execute(mk_ins, records)


def push_actors_directors(engine: Engine, credits_df: pd.DataFrame):
	# credits_df has id (tmdb id), cast_list (names), directors (names)
	actor_cache: Dict[str, int] = {}
	director_cache: Dict[str, int] = {}
	with engine.begin() as conn:
		for _, row in credits_df.iterrows():
			mid = int(row['id']) if 'id' in row and not pd.isna(row['id']) else None
			if mid is None:
				continue
			# actors
			cast = row.get('cast_list')
			if isinstance(cast, list):
				for name in cast:
					if not name:
						continue
					aid = _get_or_create_by_name(conn, 'actors', 'actor_id', 'name', name, actor_cache)
					if aid:
						conn.execute(text("INSERT INTO movie_actors (movie_id, actor_id) VALUES (:movie_id, :actor_id) ON CONFLICT DO NOTHING"), {'movie_id': mid, 'actor_id': int(aid)})
			# directors
			dirs = row.get('directors')
			if isinstance(dirs, list):
				for name in dirs:
					if not name:
						continue
					did = _get_or_create_by_name(conn, 'directors', 'director_id', 'name', name, director_cache)
					if did:
						conn.execute(text("INSERT INTO movie_directors (movie_id, director_id) VALUES (:movie_id, :director_id) ON CONFLICT DO NOTHING"), {'movie_id': mid, 'director_id': int(did)})


def push_all_to_postgres(conn_str: str, sample: bool = True, ratings_chunk_size: int = 100000):
	"""High-level function to read dataset files via the module readers and push to Postgres.

	Args:
		conn_str: SQLAlchemy connection string
		sample: if True, uses small samples for heavy files; else processes full ratings (chunked)
	"""
	engine = create_engine_from_connstr(conn_str)

	# read data
	movies = read_movies_metadata(nrows=5 if sample else None)
	keywords_df = read_keywords()
	credits_df = read_credits()
	links_df = read_links()
	ratings_df = read_ratings(nrows=10000) if sample else None

	# push in order
	push_movies(engine, movies)
	push_links(engine, links_df)
	push_genres_and_mappings(engine, movies)
	push_keywords_and_mappings(engine, keywords_df)
	push_actors_directors(engine, credits_df)
	if sample:
		push_ratings(engine, ratings_df, links_df, batch_size=ratings_chunk_size)
	else:
		# push ratings in chunks from CSV directly
		push_ratings_chunked(engine, ratings_path=os.path.join(DATA_DIR, 'ratings.csv'), links_df=links_df, chunk_size=ratings_chunk_size, batch_size=1000)



if __name__ == '__main__':
	# Run a small sample processing to populate data/processed and show outputs
	print('Demo: processing sample files (small reads). This will write to data/processed/')
	out = process_all(sample=True)
	print('Processed files:')
	for k, v in out.items():
		print(f' - {k}: {v}')
