from fastapi import FastAPI, status # https://fastapi.tiangolo.com/reference/status/
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.requests import Request
import os, sys, json, asyncpg, re
from pathlib import Path
from dotenv import load_dotenv
from typing import Union, List, Optional
from pydantic import BaseModel
from google import genai
from openai import OpenAI
from pgvector.asyncpg import register_vector
from contextlib import asynccontextmanager
from common.logger import logger
from common.constant import Const
from resp import resp

class DocCreate(BaseModel):
    title: str
    content: str
    metadata: Optional[dict] = None

class DocSearch(BaseModel):
    query: str
    limit: int = 5

origins = ["http://localhost:5173", "https://hushsbay.com:446", "https://hushsbay.com:447"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ACL_FILE = os.path.join(BASE_DIR, "server.acl")
serverkeyArr = [ln.strip() for ln in Path(ACL_FILE).read_text(encoding="utf-8").splitlines() if ln.strip()]

load_dotenv()
DATABASE_URL = os.getenv("NEON_DATABASE_URL")
clientEmbed = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
clientChat = genai.Client(api_key=os.getenv("GENAI_API_KEY"))

# on_event('startup'/'shutdown') 방식은 deprecated되어 lifespan 사용
# Application lifespan: 생성시 DB풀 만들고 종료시 닫음
# - 풀은 app.state.pool에 저장
# - 기존 코드의 전역 `pool` 변수를 사용하던 곳을 위해 module-level pool 변수도 설정
pool = None  # 데이터베이스 연결 풀 (하위 호환을 위해 module-level 변수 유지)
@asynccontextmanager
async def lifespan(app: FastAPI):
    global pool
    pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=10, command_timeout=60) # max_inactive_connection_lifetime=300  # 비활성 연결 수명
    async with pool.acquire() as conn: # pgvector 등록 (한번만 실행)
        await register_vector(conn)
    app.state.pool = pool # app.state에 보관해 다른 핸들러에서 접근 가능하도록 함
    try:
        yield
    finally:
        try:
            await pool.close()
        except Exception:
            logger.exception("Error closing DB pool on shutdown")

app = FastAPI(lifespan=lifespan) # localhost:8000, http://223.130.152.72:8000
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
logger.info("Server started.")
print(f"DIAG: sys.executable={sys.executable}")
print(f"DIAG: sys.version={sys.version.splitlines()[0]}")

def get_embedding(text: str) -> List[float]: # 임베딩 생성 함수
    response = clientEmbed.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

@app.post("/gigwork_doc_add", response_model=Union[resp.Common, resp.BaseModel])
async def create_doc(doc: DocCreate):
    try:
        # server_key = data.server_key # 공통 라이브러리로 빼든지 필터나 인터셉터 개념의 전역처리 수준으로 빼기
        # if server_key not in serverkeyArr:
        #    return resp.rsError(Const.CODE_NOT_FOUND, '허용된 서버키가 아닙니다: ' + server_key) # try-except의 except로 넘어가지 않고 바로 응답
        #    raise RuntimeError('허용된 서버키가 아닙니다: ' + server_key) # 바로 응답하지 않고 try-except의 except로 넘어감
        embedding = get_embedding(doc.content) # 임베딩 생성
        async with pool.acquire() as conn:
            result = await conn.fetchrow(
                """
                INSERT INTO docs (title, content, embedding, metadata)
                VALUES ($1, $2, $3::vector, $4)
                RETURNING id, title, created_at
                """,
                doc.title, doc.content, json.dumps(embedding), json.dumps(doc.metadata) # embed를 텍스트로 전달
            ) # print(f"[result @@@@@]\n{result}")
        try:
            rec = dict(result) if result is not None else {}
        except Exception:
            rec = {
                'id': result['id'],
                'title': result['title'],
                'created_at': result['created_at']
            }
        created_at = rec.get('created_at')
        if hasattr(created_at, 'isoformat'):
            try:
                created_at = created_at.isoformat()
            except Exception:
                pass
        return { # Only return JSON-serializable objects. Avoid including asyncpg.Record.
            "rs": { # code와 msg는 기본적으로 상속
                "id": rec.get('id'),
                "title": rec.get('title'),
                "created_at": created_at
            }
        }
    except Exception as e: # raise HTTPException(status_code=500, detail=str(e))
        logger.exception("create_doc Error : %s", e)
        # Return a structured error response for single-document create
        return resp.rsError(Const.CODE_NOT_OK, str(e), True)
    
@app.get("/gigwork_doc_query/{docid}", response_model=Union[resp.Common, resp.BaseModel])
async def get_doc(docid: int):
    try:
        async with pool.acquire() as conn:
            result = await conn.fetchrow(
                "SELECT id, title, content, metadata, created_at FROM docs WHERE id = $1 ",
                docid
            )    
        if not result: # raise HTTPException(status_code=404, detail="Document not found")
            return resp.rsError(Const.CODE_NOT_FOUND, Const.MSG_NOT_FOUND)
        return {
            "rs": dict(result)
        }
    except Exception as e:
        logger.exception("get_doc Error : %s", e)
        return resp.rsError(Const.CODE_NOT_OK, str(e), True)


@app.post("/gigwork_doc_add_list", response_model=Union[resp.Common, resp.BaseModel])
async def create_doc_list(docs: List[DocCreate]):
    """Bulk insert multiple documents. Returns inserted ids and count."""
    try:
        inserted_ids = []
        async with pool.acquire() as conn:
            async with conn.transaction():
                for d in docs:
                    embedding = get_embedding(d.content)
                    result = await conn.fetchval(
                        """
                        INSERT INTO docs (title, content, embedding, metadata)
                        VALUES ($1, $2, $3::vector, $4)
                        RETURNING id
                        """,
                        d.title, d.content, json.dumps(embedding), json.dumps(d.metadata)
                    )
                    inserted_ids.append(result)
        return {
            "rs": {
                "inserted_ids": inserted_ids,
                "count": len(inserted_ids)
            }
        }
    except Exception as e:
        logger.exception("create_doc_list Error : %s", e)
        return resp.rsError(Const.CODE_NOT_OK, str(e), True)
    
# 예) 벡터 검색 (수동 임베딩 삽입 후)
# SELECT title, content, 1 - (embedding <=> '[0.1, 0.2, ...]') as similarity
#   FROM docs
#  ORDER BY embedding <=> '[0.1, 0.2, ...]' LIMIT 5
@app.post("/gigwork_doc_search", response_model=Union[resp.Common, resp.BaseModel])
async def search_doc(search: DocSearch):
    try:
        print(f'[search.query ###]\n{search.query}')
        query_embedding = get_embedding(search.query) # 1) 쿼리 임베딩 생성
        # asyncpg/postgres pgvector: pass vector as text literal (e.g. '[0.1, 0.2, ...]') to avoid codec errors
        try:
            query_embedding_param = json.dumps(query_embedding)
        except Exception:
            # fallback: coerce to str
            query_embedding_param = str(query_embedding)
        async with pool.acquire() as conn:
            # Some drivers/PG versions have trouble binding a text parameter and casting to vector.
            # Safest approach: inline the vector literal into the SQL and keep limit as a parameter.
            embedding_literal = query_embedding_param.replace("'", "''")
            sql = (
                """
                SELECT id, title, content, metadata, 1 - (embedding <=> '""" + embedding_literal + """'::vector) as similarity
                FROM docs
                ORDER BY embedding <=> '""" + embedding_literal + """'::vector LIMIT $1
                """
            )
            results = await conn.fetch(sql, search.limit)
            # build structured context items (id, title, snippet, similarity)
            context_items = []
            for r in results:
                try:
                    snippet = r["content"]
                except Exception:
                    snippet = str(r.get("content", ""))
                # keep snippet reasonably sized to avoid token explosion
                if isinstance(snippet, str) and len(snippet) > 800:
                    snippet = snippet[:800] + "..."
                context_items.append({
                    "id": r["id"],
                    "title": r.get("title"),
                    "snippet": snippet,
                    "metadata": r.get("metadata"),
                    "similarity": float(r["similarity"])
                })

        # safe dump: metadata may contain non-serializable types, use default=str
        print(f'[context_items ###]\n{json.dumps(context_items, ensure_ascii=False, default=str)}')

        # 반드시 명시할 항목 
        # 출력 형식(반드시 JSON, 키 이름, 타입 등)
        # 포함할 필드(예: answer, sources[id, similarity], optional notes)
        # 길이/스타일(예: 대화체, 2~4문장, 친근한 톤)
        # 예외 규칙(모르면 추측하지 말고 "출처없음"을 표시 등)
        # 간결 버전:
        # "당신은 채팅형 도우미입니다. 아래 검색 결과를 읽고 사용자의 질문에 대해 사람이 말하듯 자연스럽고 친근한 문장으로 2~4문장 이내로 
        # 요약해 응답하십시오. 응답은 반드시 유효한 JSON 하나로만 출력하세요. JSON 키는 다음과 같습니다: 
        # answer (문자열), sources (문서 목록). sources 항목은 각 요소가 {"id": 문서id, "similarity": 유사도(소수)} 형태여야 합니다. 
        # 출처가 불충분하면 answer는 솔직하게 '정보 부족'으로 응답하고 sources는 빈 배열로 하세요."
        # 더 엄격한(예시 포함) 버전:
        # "당신은 검색 결과를 종합해 사람처럼 간단히 대답하는 채팅형 어시스턴트입니다. 출력은 반드시 순수 JSON여야 하며, 
        # 정확한 스키마는 다음과 같습니다:
        # {
        #   "answer": "(문장)",
        #   "sources": [{"id": 숫자, "similarity": 숫자}, ...],
        #   "note": "(선택, 필요 시)"\n 
        # }
        # User의 질문에 먼저 직접 답을 간결히 쓰고, 각 주장 옆에 출처 id를 괄호로 붙이지 말고 sources 배열에만 출처를 나열하세요. 
        # 추측하지 말고 정보가 부족하면 answer에 "정보 부족"으로 응답하고 sources는 []로 하세요."
        system_instruction = ( # system instruction: Gemini에 대화형 요약과 JSON 출력을 요구
              "당신은 검색 결과를 종합하여 채팅 UI용으로 간결하고 대화체로 응답하는 도우미입니다. "
              "항상 출처 목록을 포함하세요. 출력은 반드시 유효한 JSON이어야 하며, 키는 다음과 같습니다: "
              "answer(문자열), sources(각 항목은 id(숫자)와 similarity(소수)를 가진 객체 형태의 배열). "
              "답변은 2~4문장으로 간결하게 유지하세요. 정보가 불충분하면 answer에 '정보 부족'이라고 쓰고 sources는 빈 배열로 하세요."
        )

        user_prompt = (
            f"사용자 질의: {search.query}\n\n검색 결과(id, title, snippet, similarity):\n" + json.dumps(context_items, ensure_ascii=False)
            + "\n\n위의 시스템 지침에 따라, 추가 설명 없이 오직 유효한 JSON 객체만 출력하세요."
        )

        response = clientChat.models.generate_content(
            model="gemini-2.5-pro",
            contents=[system_instruction, user_prompt],
            config=genai.types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_modalities=["TEXT"],
                automatic_function_calling=genai.types.AutomaticFunctionCallingConfig(disable=True)
            )
        )

        print(f'[response ###]\n{response}')

        # extract a simple natural-language reply (prefer SDK fields, then JSON, then Hangul text)
        reply_obj = None
        try:
            # 1) Prefer structured SDK fields (candidates, content, text, message)
            cands = getattr(response, "candidates", None)
            if cands:
                for cand in cands:
                    # candidate can be dict-like or object
                    if isinstance(cand, dict):
                        # direct text-like keys
                        for k in ("answer", "text", "reply", "content", "message"):
                            v = cand.get(k)
                            if isinstance(v, str) and v.strip():
                                reply_obj = v.strip()
                                break
                        if reply_obj:
                            break
                        # nested content list
                        cont = cand.get("content")
                        if isinstance(cont, list):
                            for it in cont:
                                if isinstance(it, dict) and isinstance(it.get("text"), str) and it.get("text").strip():
                                    reply_obj = it.get("text").strip()
                                    break
                            if reply_obj:
                                break
                    else:
                        # object with attributes
                        for attr in ("text", "content", "message"):
                            if hasattr(cand, attr):
                                val = getattr(cand, attr)
                                if isinstance(val, str) and val.strip():
                                    reply_obj = val.strip()
                                    break
                                if isinstance(val, list):
                                    for it in val:
                                        # items may be objects or dicts
                                        if hasattr(it, "text") and isinstance(getattr(it, "text"), str) and getattr(it, "text").strip():
                                            reply_obj = getattr(it, "text").strip()
                                            break
                                        if isinstance(it, dict) and isinstance(it.get("text"), str) and it.get("text").strip():
                                            reply_obj = it.get("text").strip()
                                            break
                                    if reply_obj:
                                        break
                        if reply_obj:
                            break

            # 2) Try other top-level fields if still empty
            if not reply_obj:
                for attr in ("output", "text", "content"):
                    if hasattr(response, attr):
                        val = getattr(response, attr)
                        if isinstance(val, str) and val.strip():
                            reply_obj = val.strip()
                            break
                        if isinstance(val, list) and val:
                            first = val[0]
                            if isinstance(first, str) and first.strip():
                                reply_obj = first.strip()
                                break
                            if isinstance(first, dict):
                                for k in ("text", "answer", "content"):
                                    if k in first and isinstance(first[k], str) and first[k].strip():
                                        reply_obj = first[k].strip()
                                        break
                                if reply_obj:
                                    break
                            else:
                                for k in ("text", "content", "message"):
                                    if hasattr(first, k):
                                        fv = getattr(first, k)
                                        if isinstance(fv, str) and fv.strip():
                                            reply_obj = fv.strip()
                                            break
                                if reply_obj:
                                    break

            # 3) Attempt to parse JSON from the string representation
            if not reply_obj:
                resp_text = str(response)
                first_brace = resp_text.find('{')
                parsed = None
                if first_brace != -1:
                    possible = resp_text[first_brace:]
                    try:
                        parsed = json.loads(possible)
                    except Exception:
                        try:
                            parsed = json.loads(resp_text)
                        except Exception:
                            parsed = None
                if isinstance(parsed, dict):
                    for key in ("answer", "text", "reply", "content"):
                        if key in parsed and isinstance(parsed[key], str) and parsed[key].strip():
                            reply_obj = parsed[key].strip()
                            break

            # 4) Fallback: extract longest Hangul-containing substring from repr (good heuristic for Korean)
            if not reply_obj:
                resp_text = str(response)
                # find Korean / Hangul sequences (include basic punctuation and spaces)
                hangul_matches = re.findall(r"[\uac00-\ud7a3\s\.,!?]+", resp_text)
                if hangul_matches:
                    reply_obj = max(hangul_matches, key=len).strip()

            # 5) Last resort: strip metadata-like tail and use remainder
            if not reply_obj:
                resp_text = str(response)
                last_paren = resp_text.rfind(')')
                candidate = resp_text[last_paren+1:].strip() if last_paren != -1 else resp_text
                cut = re.split(r"usage_metadata=|parsed=|response_id=", candidate)[0].strip()
                reply_obj = cut if cut else str(response)

            if not isinstance(reply_obj, str):
                reply_obj = str(reply_obj)
            reply_obj = reply_obj.strip()
        except Exception:
            reply_obj = str(response)

        return {
            "rs": [
                {
                    "id": r['id'],
                    "title": r['title'],
                    "content": (r['content'][:200] + "...") if isinstance(r.get('content'), str) else str(r.get('content')),
                    "similarity": float(r['similarity']),
                    "metadata": r.get('metadata')
                }
                for r in results
            ],
            "reply": reply_obj
        }
    except Exception as e:
        logger.exception("search_doc Error : %s", e)
        return resp.rsError(Const.CODE_NOT_OK, str(e), True)
    
@app.get("/gigwork_doc_stats")
async def get_stats():
    async with pool.acquire() as conn:
        total_docs = await conn.fetchval("SELECT COUNT(*) FROM docs")
        db_size = await conn.fetchval(
            "SELECT pg_size_pretty(pg_database_size(current_database()))"
        ) # pg_size_pretty(pg_total_relation_size('docs')) as table_size   
    return {
        "rs": {
            "total_documents": total_docs,
            "database_size": db_size
        }
    }

# 예를 들어, localhost:8000/gigwork_doc_query/docid 라우팅인데 localhost:8000/gigwork_doc_query 만으로 요청시
# fastapi가 { "detail": "Not Found" }으로 응답하는데 이는 아래 @app.exception_handler(Exception)로 걸리지 않고 있음
# 이 부분은 클라이언트에서 응답핸들링 공통 모듈을 작성하기로 함 (아래 { "detail": { "code": Const.CODE_NOT_OK, "msg": str(ex) } }과 code,msg 없는 경우 둘 다 커버하기)
    
# CORS 미들웨어가 이미 설정되어 있지만, 전역 예외 핸들러가 별도의 응답을 반환할 때는 명시적으로 CORS 헤더를 포함해 주는 것이 안전함
# 더 좋은 방법은 예외 핸들러가 직접 CORS 처리를 하느니 CORS 미들웨어가 항상 응답 헤더를 붙이도록 설정하거나, 
# 예외 핸들러에서 app.middleware('http') 같은 공통 로직을 통해 헤더를 보장하는 구조를 향후 고려
@app.exception_handler(Exception) # FastAPIHTTPException)
async def custom_http_exception_handler(request: Request, ex: Exception): # FastAPIHTTPException):
    logger.exception("Unhandled exception : %s", ex)
    # Browser may block access to response body if CORS headers are missing
    # Ensure we echo the Origin header (if present) so the browser can read the response
    origin = request.headers.get("origin")
    cors_headers = {}
    if origin:
        cors_headers["Access-Control-Allow-Origin"] = origin
        cors_headers["Access-Control-Allow-Credentials"] = "true"
    return JSONResponse( # Return a JSON body with details. Use ex.__str__() so messages propagate
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={ "detail": { "code": Const.CODE_NOT_OK, "msg": str(ex) } },
        headers=cors_headers
    )
