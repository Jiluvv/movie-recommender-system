"""Simple CLI to manage users: register and authenticate.

Usage examples:
  python3 user_manage.py register --email alice@example.com --password secret --conn "postgresql+psycopg2://..."
  python3 user_manage.py auth --email alice@example.com --password secret --conn $DB_CONN

If --conn is not provided, the script looks for the DB_CONN environment variable.
"""
import os
import argparse
from getpass import getpass

from recsys import register_user, authenticate_user


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd')

    reg = sub.add_parser('register')
    reg.add_argument('--email', required=False)
    reg.add_argument('--password', required=False)
    reg.add_argument('--conn', required=False)

    auth = sub.add_parser('auth')
    auth.add_argument('--email', required=False)
    auth.add_argument('--password', required=False)
    auth.add_argument('--conn', required=False)

    args = p.parse_args()
    if args.cmd is None:
        p.print_help()
        return

    conn = args.conn or os.environ.get('DB_CONN')
    if not conn:
        print('Please provide a connection string with --conn or set DB_CONN environment variable')
        return

    if args.cmd == 'register':
        email = args.email or input('email: ')
        password = args.password or getpass('password: ')
        uid = register_user(conn, email, password)
        print(f'Created user id: {uid}')

    if args.cmd == 'auth':
        email = args.email or input('email: ')
        password = args.password or getpass('password: ')
        uid = authenticate_user(conn, email, password)
        if uid is None:
            print('Authentication failed')
        else:
            print(f'Authenticated user id: {uid}')


if __name__ == '__main__':
    main()
