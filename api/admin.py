"""Create an administrator interactively; never auto-promote an email supplied by a visitor."""
from getpass import getpass
from sqlalchemy.orm import Session
from sqlalchemy import select
from .db import migrate,engine,User,password_hash
def main():
    migrate();email=input("Admin email: ").strip().lower();pw=getpass("Password (10+ characters): ")
    if len(pw)<10 or len(pw)>128 or "@" not in email:raise ValueError("Invalid credentials")
    with Session(engine) as s:
        if s.scalar(select(User).where(User.email==email)):raise ValueError("Account already exists; do not change existing roles implicitly.")
        s.add(User(email=email,password=password_hash(pw),role="admin"));s.commit()
    print("Administrator created.")
if __name__=="__main__":main()
