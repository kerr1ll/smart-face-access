import sqlite3
import numpy as np
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "faces.db"


def init_db():
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL, 
                embedding BLOB NOT NULL
                )
            """)

def add_face(name: str, embedding: np.ndarray):
    embedding_bytes = embedding.astype(np.float32).tobytes()

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
                "INSERT INTO faces (name, embedding) VALUES (?, ?)",
                (name, embedding_bytes)
        )

def load_faces():
    with sqlite3.connect(DB_PATH) as connection:
        rows = connection.execute(
            "SELECT name, embedding FROM faces"
        ).fetchall()

    faces = []

    for name, embedding_bytes in rows:
        embedding = np.frombuffer(
            embedding_bytes, dtype=np.float32
        )

        faces.append((name,embedding))
    return faces

def delete_face(name:str):
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            "DELETE FROM faces WHERE name = ?", (name,)
        )



if __name__ =="__main__":
    init_db()
    print("DATABASE INITIALIZED")