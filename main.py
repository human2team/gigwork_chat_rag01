from fastapi import FastAPI, status # https://fastapi.tiangolo.com/reference/status/
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.requests import Request
import os, sys, json, asyncpg, re # type: ignore
from pathlib import Path
from dotenv import load_dotenv # type: ignore
from typing import Union, List, Optional
from pydantic import BaseModel
from google import genai
from openai import OpenAI # type: ignore
from pgvector.asyncpg import register_vector # type: ignore
from contextlib import asynccontextmanager
from common.logger import logger
from common.constant import Const
from resp import resp
##...
class DocCreate(BaseModel): # request_model
    title: str
    content: str
    metadata: Optional[dict] = None

class DocSearch(BaseModel): # request_model
    query: str
    limit: int = 5

origins = ["http://localhost:5173", "https://hushsbay.com:446", "https://hushsbay.com:447"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ACL_FILE = os.path.join(BASE_DIR, "server.acl") # ln.strip() : 결과가 빈 문자열이 아니면(True, 내용 있는 줄이면) 처리. 공백/빈 줄은 제외
serverkeyArr = [ln.strip() for ln in Path(ACL_FILE).read_text(encoding="utf-8").splitlines() if ln.strip()]

load_dotenv()
DATABASE_URL = os.getenv("NEON_DATABASE_URL")
clientEmbed = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) # 벡터 핸들링 전용
clientChat = genai.Client(api_key=os.getenv("GENAI_API_KEY")) # LLM 

# Application lifespan: 생성시 DB풀 만들고 종료시 닫음 (기존 on_event('startup'/'shutdown')는 deprecated)
# - 풀은 app.state.pool에 저장
# - 기존 코드의 전역 `pool` 변수를 사용하던 곳을 위해 module-level pool 변수도 설정
pool = None  # 데이터베이스 연결 풀 (하위 호환을 위해 module-level 변수 유지)
@asynccontextmanager
async def lifespan(app: FastAPI):
    global pool
    pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=10, command_timeout=60) # max_inactive_connection_lifetime=300  # 비활성 연결 수명
    async with pool.acquire() as conn: # conn = pool.acquire()를 비동기적으로 호출하고 아래 블럭이 끝나면 자동으로 리소스 해제함
        await register_vector(conn) # 한번만 등록
    app.state.pool = pool # app.state에 보관해 다른 핸들러에서 접근 가능하도록 함
    try:
        yield # 여기까지 실행하고, 이제 애플리케이션(또는 엔드포인트)이 요청을 처리하도록 넘겨줘라고 하는 것임
    finally: # yield를 사용한 의존성 컨텍스트가 끝날 때) 실행 : 여기서는 FastAPI가 종료될 때를 의미함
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
    response = clientEmbed.embeddings.create(model="text-embedding-3-small", input=text)
    return response.data[0].embedding

@app.post("/gigwork/doc_add", response_model=Union[resp.Common, resp.BaseModel])
async def create_doc(doc: DocCreate):
    try:
        # server_key = data.server_key # 공통 라이브러리로 빼든지 필터나 인터셉터 개념의 전역처리 수준으로 빼기
        # if server_key not in serverkeyArr:
        #    return resp.rsError(Const.CODE_NOT_FOUND, '허용된 서버키가 아닙니다: ' + server_key) # try-except의 except로 넘어가지 않고 바로 응답
        #    raise RuntimeError('허용된 서버키가 아닙니다: ' + server_key) # 바로 응답하지 않고 try-except의 except로 넘어감
        embedding = get_embedding(doc.content) # 임베딩 생성
        async with pool.acquire() as conn:
            result = await conn.fetchrow( # ::vector => $3을 vector 타입으로 처리하는 형 변환 지시자
                """
                INSERT INTO docs (title, content, embedding, metadata)
                VALUES ($1, $2, $3::vector, $4)
                RETURNING id, title, created_at
                """,
                doc.title, doc.content, json.dumps(embedding), json.dumps(doc.metadata) # json.dumps를 사용해 텍스트로 전달
            ) # print(f"[result @@@@@]\n{result}")
        # result는 asyncpg가 반환하는 asyncpg.Record 객체이거나(쿼리 성공 시) None(행이 없을 때)
        # asyncpg.Record는 dict처럼 동작하며, result['id'] 또는 result.id 형태로 컬럼에 접근할 수 있음
        # JSON으로 응답하려면 asyncpg.Record를 바로 반환하지 말고 dict(result)로 변환해야 함 (Record는 직접 직렬화 불가)
        # created_at 같은 필드는 datetime 객체일 수 있으므로 str/isoformat으로 변환해 주기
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
            try: # ISO 8601 문자열로 변환(예: "2025-11-10T13:45:30")
                created_at = created_at.isoformat()
            except Exception: # 예외가 발생하더라도 프로그램을 강제 종료하지 않고 
                pass # 다음 코드로 넘어가게 하여 프로그램이 비정상적으로 종료되는 것을 방지
        return {
            "rs": { # code와 msg는 기본적으로 상속
                "id": rec.get('id'),
                "title": rec.get('title'),
                "created_at": created_at
            }
        }
    except Exception as e: # raise HTTPException(status_code=500, detail=str(e))
        logger.exception("create_doc Error : %s", e)
        return resp.rsError(Const.CODE_NOT_OK, str(e), True)
    
@app.get("/gigwork/doc_query/{docid}", response_model=Union[resp.Common, resp.BaseModel])
async def get_doc(docid: int):
    try:
        async with pool.acquire() as conn:
            result = await conn.fetchrow(
                "SELECT id, title, content, metadata, created_at FROM docs WHERE id = $1",
                docid
            )
        if not result: # raise HTTPException(status_code=404, detail="Document not found")
            return resp.rsError(Const.CODE_NOT_FOUND, Const.MSG_NOT_FOUND)
        return {
            "rs": dict(result) # asyncpg.Record를 바로 반환하지 말고 dict(result)로 변환해야 함
        }
    except Exception as e:
        logger.exception("get_doc Error : %s", e)
        return resp.rsError(Const.CODE_NOT_OK, str(e), True)

@app.post("/gigwork/doc_add_list", response_model=Union[resp.Common, resp.BaseModel])
async def create_doc_list(docs: List[DocCreate]):
    try:
        inserted_ids = []
        async with pool.acquire() as conn:
            async with conn.transaction():
                for d in docs:
                    embedding = get_embedding(d.content)
                    result = await conn.fetchval( # fetchrow()가 아님. 결과의 1행, 1열 단일 값(value)만 반환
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
    
# 예) 벡터 검색
# SELECT title, content, 1 - (embedding <=> '[0.1, 0.2, ...]') as similarity
#   FROM docs
#  ORDER BY embedding <=> '[0.1, 0.2, ...]' LIMIT 5
# embedding <=> '[...]' : 벡터 연산자(사용중인 벡터 확장(pgvector 등)에서 정의된 "거리" 연산)
# 값이 작을수록 벡터가 더 가까움. 1 - (거리) : 거리를 유사도로 변환하려는 간단한 연산(거리가 0이면 similarity=1)
# 이 변환은 거리 값이 0..1 범위라는 가정하에 의미가 있음 (모델/메트릭에 따라 값 범위가 다르면 적절하지 않을 수 있음)
@app.post("/gigwork/doc_search", response_model=Union[resp.Common, resp.BaseModel])
async def search_doc(search: DocSearch):
    try:
        print(f'[search.query ###]\n{search.query}')
        query_embedding = get_embedding(search.query)
        try: # asyncpg/postgres pgvector: pass vector as text literal (e.g. '[0.1, 0.2, ...]') to avoid codec errors
            query_embedding_param = json.dumps(query_embedding)
        except Exception: # fallback: coerce to str
            query_embedding_param = str(query_embedding)
        async with pool.acquire() as conn:
            # Some drivers/PG versions have trouble binding a text parameter and casting to vector.
            # Safest approach: inline the vector literal into the SQL and keep limit as a parameter.
            # SQL에서 문자열 리터럴은 작은따옴표(')로 감싸므로, 리터럴 안에 작은따옴표가 있으면 SQL 문법 오류 발생
            # SQL 표준(및 Postgres)에서는 문자열 내부의 작은따옴표를 두 개의 작은따옴표('')로 이스케이프
            # 따라서 아래는 임베딩 문자열(예: "[0.1, 0.2, ...]")을 SQL에 직접 넣을 때 작은따옴표 때문에 생기는 문법 오류를 막기 위함
            embedding_literal = query_embedding_param.replace("'", "''")
            sql = (
                """
                SELECT id, title, content, metadata, 1 - (embedding <=> '""" + embedding_literal + """'::vector) as similarity
                FROM docs
                ORDER BY embedding <=> '""" + embedding_literal + """'::vector LIMIT $1
                """
            )
            results = await conn.fetch(sql, search.limit)
            # LIMIT $1에 search.limit(예: 5)을 넘기면 SQL은 "최대 5개"를 반환 
            # 테이블에 5개 이상 행이 있으면 항상 5개가 돌아옴 (유사도 낮아도 상관없음)
            # 실제로 관련성이 높은 게 3개뿐이면 나머지 2개는 관련성 낮은(또는 유사도 작은) 문서가 채워짐
            # 즉 현재 쿼리는 "상위 N개"를 가져올 뿐, 유사도 임계값(threshold)으로 필터링하지 않음
            # 행 전체가 3개뿐이면 3개만 반환. ORDER BY embedding <=> vector 는 벡터 거리(작을수록 가까움)로 정렬
            # LIMIT는 정렬후 결과 개수를 자름. 필터링(WHERE)을 별도로 명시하지 않으면 적용되지 않음
            # Variant A: inline embedding literal (replace <EMBEDDING_LITERAL> with your escaped JSON vector)
            # -- params: $1 = limit, $2 = min_similarity (e.g. 0.5)
            # SELECT id, title, content, metadata, similarity
            # FROM (
            # SELECT id, title, content, metadata,
            #         1 - (embedding <=> '<EMBEDDING_LITERAL>'::vector) AS similarity
            # FROM docs
            # WHERE embedding IS NOT NULL
            # ) t
            # WHERE t.similarity >= $2
            # ORDER BY t.similarity DESC
            # LIMIT $1;
            # -- Variant B: parameterized (if your driver supports binding a vector param)
            # -- params: $1 = embedding_literal_text (e.g. '[0.1,0.2,...]'), $2 = min_similarity (e.g. 0.5), $3 = limit
            # SELECT id, title, content, metadata,
            #     1 - (embedding <=> $1::vector) AS similarity
            # FROM docs
            # WHERE embedding IS NOT NULL
            # AND (1 - (embedding <=> $1::vector)) >= $2
            # ORDER BY similarity DESC
            # LIMIT $3;
            context_items = [] # build structured context items (id, title, snippet, similarity)
            for r in results:
                try:
                    snippet = r["content"]
                except Exception:
                    snippet = str(r.get("content", ""))
                if isinstance(snippet, str) and len(snippet) > 800:
                    snippet = snippet[:800] + "..." # keep snippet reasonably sized to avoid token explosion
                context_items.append({
                    "id": r["id"],
                    "title": r.get("title"),
                    "snippet": snippet,
                    "metadata": r.get("metadata"),
                    "similarity": float(r["similarity"])
                })
        # safe dump: metadata may contain non-serializable types, use default=str
        print(f'[context_items ###]\n{json.dumps(context_items, ensure_ascii=False, default=str)}')
        # 아래는 LLM 관련임. 반드시 명시할 항목을 정리한 것임
        # - 출력 형식 (반드시 JSON, 키 이름, 타입 등)
        # - 포함할 필드 (예: answer, sources[id, similarity], optional notes)
        # - 길이/스타일(예: 대화체, 2~4문장, 친근한 톤)
        # - 예외 규칙 (모르면 추측하지 말고 "출처없음"을 표시 등)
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
            model="gemini-2.5-flash-lite", #model="gemini-2.5-pro" 보다 현저히 빠름, (비용 체크 필요)
            contents=[system_instruction, user_prompt],
            config=genai.types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_modalities=["TEXT"],
                automatic_function_calling=genai.types.AutomaticFunctionCallingConfig(disable=True)
            )
        )
        print(f'[response ###]\n{response}')
        reply_obj = None # extract a simple natural-language reply (prefer SDK fields, then JSON, then Hangul text)
        try: # 1) Prefer structured SDK fields (candidates, content, text, message)
            cands = getattr(response, "candidates", None)
            if cands:
                for cand in cands:
                    if isinstance(cand, dict): # candidate can be dict-like or object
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
                    else: # object with attributes
                        for attr in ("text", "content", "message"):
                            if hasattr(cand, attr):
                                val = getattr(cand, attr)
                                if isinstance(val, str) and val.strip():
                                    reply_obj = val.strip()
                                    break
                                if isinstance(val, list):
                                    for it in val: # items may be objects or dicts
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
            if not reply_obj: # 2) Try other top-level fields if still empty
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
            if not reply_obj: # 3) Attempt to parse JSON from the string representation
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
            if not reply_obj: # 4) Fallback: extract longest Hangul-containing substring from repr (good heuristic for Korean)
                resp_text = str(response) # find Korean / Hangul sequences (include basic punctuation and spaces)
                hangul_matches = re.findall(r"[\uac00-\ud7a3\s\.,!?]+", resp_text)
                if hangul_matches:
                    reply_obj = max(hangul_matches, key=len).strip()
            if not reply_obj: # 5) Last resort: strip metadata-like tail and use remainder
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
    
@app.get("/gigwork/doc_stats")
async def get_stats():
    async with pool.acquire() as conn:
        total_docs = await conn.fetchval("SELECT COUNT(*) FROM docs")
        db_size = await conn.fetchval( # pg_size_pretty(pg_total_relation_size('docs')) as table_size   
            "SELECT pg_size_pretty(pg_database_size(current_database()))"
        )
    return {
        "rs": {
            "total_documents": total_docs,
            "database_size": db_size
        }
    }

# 예를 들어, localhost:8000/gigwork/doc_query/docid 라우팅인데 localhost:8000/gigwork/doc_query 만으로 요청시
# fastapi가 { "detail": "Not Found" }으로 응답하는데 아래 @app.exception_handler(Exception)로 걸리지 않고 있음
# 이 부분은 클라이언트에서 응답핸들링 공통 모듈을 작성하기로 함 
# - 그 경우 1) 아래 { "detail": { "code": Const.CODE_NOT_OK, "msg": str(ex) } }과 2) code,msg 없는 경우 둘 다 커버하기
    
# CORS 미들웨어가 이미 설정되어 있지만, 전역 예외 핸들러가 별도의 응답을 반환할 때는 명시적으로 CORS 헤더를 포함해 주는 것이 안전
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
