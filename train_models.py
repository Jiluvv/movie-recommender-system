"""
Pretrain LightFM and simple GNN models and save them to disk under data/processed/models/.

Run: python3 train_models.py --conn <db_conn> --lightfm-epochs 10 --gnn-epochs 5
"""
import os
import argparse

import pandas as pd

from recsys import (
    load_data_from_db,
    train_lightfm,
    save_lightfm_pack,
    train_simple_gnn,
    save_gnn_pack,
)


def main(conn_str: str, lf_epochs: int = 10, gnn_epochs: int = 5):
    movies, ratings, keywords = load_data_from_db(conn_str)
    # train LightFM
    print('Training LightFM...')
    lf_pack = train_lightfm(ratings, epochs=lf_epochs)
    if lf_pack is not None:
        path = save_lightfm_pack(lf_pack)
        print('Saved LightFM pack to', path)
    else:
        print('LightFM not available; skipped')

    # train GNN
    print('Training simple GNN...')
    gnn_pack = train_simple_gnn(ratings, epochs=gnn_epochs)
    if gnn_pack is not None:
        path = save_gnn_pack(gnn_pack)
        print('Saved GNN pack to', path)
    else:
        print('GNN (PyTorch) not available; skipped')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--conn', required=True)
    p.add_argument('--lightfm-epochs', type=int, default=10)
    p.add_argument('--gnn-epochs', type=int, default=5)
    args = p.parse_args()
    main(args.conn, lf_epochs=args.lightfm_epochs, gnn_epochs=args.gnn_epochs)
