from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from datetime import datetime, timedelta
import jwt
import hashlib
import logging

# ---------------- CONFIG ----------------

SECRET_KEY = "CHANGE_ME_SECRET"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

app = FastAPI(title="User Auth + Token System")

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")

# ---------------- LOGGING ----------------

logging.basicConfig(
    filename="server.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ---------------- IN-MEMORY DATABASE ----------------

users_db = {}   # {username: {"password": hashed, "tokens": int}}


# ---------------- HELPERS ----------------

def hash_password(password: str):
    return hashlib.sha256(password.encode()).hexdigest()


def authenticate_user(username: str, password: str):
    if username not in users_db:
        return False
    return users_db[username]["password"] == hash_password(password)


def create_access_token(data: dict):
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    data.update({"exp": expire})
    return jwt.encode(data, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")

        if username not in users_db:
            raise HTTPException(status_code=401, detail="Invalid user in token")

        return username

    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")

    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token")


# ---------------- MODELS ----------------

class SignupModel(BaseModel):
    username: str
    password: str


class DeleteUserModel(BaseModel):
    username: str
    password: str


class AddTokensModel(BaseModel):
    username: str
    credit_card: str
    amount: int


# ---------------- ENDPOINTS ----------------

@app.post("/signup")
def signup(data: SignupModel):
    if data.username in users_db:
        raise HTTPException(status_code=400, detail="User already exists")

    users_db[data.username] = {
        "password": hash_password(data.password),
        "tokens": 0
    }

    logging.info(f"User {data.username} registered")

    return {"status": "user created"}


@app.post("/login")
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    if not authenticate_user(form_data.username, form_data.password):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_access_token({"sub": form_data.username})

    return {"access_token": token, "token_type": "bearer"}


@app.get("/tokens/{username}")
def get_tokens(username: str):
    if username not in users_db:
        raise HTTPException(status_code=404, detail="User not found")

    return {"tokens": users_db[username]["tokens"]}


@app.post("/add_tokens")
def add_tokens(data: AddTokensModel):
    if data.username not in users_db:
        raise HTTPException(status_code=404, detail="User not found")

    # simulate CC validation:
    if len(data.credit_card) < 4:
        raise HTTPException(status_code=400, detail="Credit card error")

    users_db[data.username]["tokens"] += data.amount

    logging.info(f"User {data.username} purchased {data.amount} tokens")

    return {"status": "tokens added"}


@app.delete("/remove_user")
def remove_user(data: DeleteUserModel):
    if not authenticate_user(data.username, data.password):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    del users_db[data.username]

    logging.info(f"User {data.username} deleted")

    return {"status": "user deleted"}