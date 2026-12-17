import os
import certifi
import mysql.connector
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", 3306)),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "summarizer_db"),
        ssl_ca=certifi.where(),
        ssl_verify_cert=True,
    )

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS temp_keywords (
            id INT AUTO_INCREMENT PRIMARY KEY,
            session_id VARCHAR(64) NOT NULL,
            word VARCHAR(100) NOT NULL,
            meaning TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_session (session_id)
        )
    """)
    conn.commit()
    cursor.close()
    conn.close()

def save_temp_keywords(session_id: str, word_meanings: list[tuple[str, str]]):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM temp_keywords WHERE session_id = %s", (session_id,))
    cursor.executemany(
        "INSERT INTO temp_keywords (session_id, word, meaning) VALUES (%s, %s, %s)",
        [(session_id, w, m) for w, m in word_meanings]
    )
    conn.commit()
    cursor.close()
    conn.close()

def fetch_temp_keywords(session_id: str) -> list[dict]:
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        "SELECT word, meaning FROM temp_keywords WHERE session_id = %s ORDER BY id ASC",
        (session_id,)
    )
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return rows

if __name__ == "__main__":
    init_db()
    save_temp_keywords("test_session", [("photovoltaic", "Relating to the conversion of light into electricity.")])
    print(fetch_temp_keywords("test_session"))