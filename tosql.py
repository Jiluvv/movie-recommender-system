from etl import push_all_to_postgres

conn_str = 'postgresql+psycopg2://hongrmuckaev:postgres@localhost:5432/movie_database'
push_all_to_postgres(conn_str, sample=True)