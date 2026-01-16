from openai import OpenAI
from dotenv import load_dotenv
import os
import sys
from openai.types.chat import ChatCompletionUserMessageParam
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode


load_dotenv()

# Configure the client to use Anthropic's OpenAI-compatible endpoint
client = OpenAI(
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    base_url="https://api.anthropic.com/v1"
)

# Get question from command-line argument
question = sys.argv[1] if len(sys.argv) > 1 else "What is observability?"

messages: list[ChatCompletionUserMessageParam] = [
    {"role": "user", "content": question}
]


tracer = trace.get_tracer("llm.tracer")

with tracer.start_as_current_span("app.get_json_from_text") as span:
    try:
        span.set_attribute('app.llm.prompt.text', messages[0]['content'])
        # Make a request to Claude
        response = client.chat.completions.create(
            model="claude-sonnet-4-20250514",  # Claude model name
            max_tokens=1024,
            messages=messages
        )

        span.set_attribute('app.llm.response.choices', len(response.choices))
        span.set_attribute('app.llm.response.prompt_tokens', response.usage.prompt_tokens)
        span.set_attribute('app.llm.response.completion_tokens', response.usage.completion_tokens)
        span.set_attribute('app.llm.response.total_tokens', response.usage.total_tokens)

        print(response.choices[0].message.content)

    except Exception as ex:
        # Track any unexpected errors.
        span.set_status(Status(StatusCode.ERROR))
        span.record_exception(ex)
