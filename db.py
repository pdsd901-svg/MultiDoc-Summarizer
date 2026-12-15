import mysql.connector

def get_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="Sh@@n2004",
        database="summarizer_db"
    )

def save_temp_keywords(session_id: str, word_meanings: list[tuple[str, str]]):
    conn = get_connection()
    cursor = conn.cursor()
    # Remove old temporary words for this session before inserting new ones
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
    # Quick connection test
    save_temp_keywords("test_session", [("algorithm", "A step-by-step procedure for solving a problem.")])
    print(fetch_temp_keywords("test_session"))