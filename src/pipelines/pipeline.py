from src.agents.agents import (
    build_search_agent,
    build_reader_agent,
    writing_chain,
    critic_chain,
    revision_chain,
)
import re


def _to_text(content) -> str:
    """Normalize LangChain message content (str or list of blocks) to plain text."""
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        )
    return content or ""


def _extract_urls(text: str, limit: int = 5) -> list[str]:
    """Pull URLs out of text, strip trailing punctuation, dedupe, prefer non-PDFs."""
    urls = [u.rstrip(").,;]") for u in re.findall(r"https?://\S+", text)]
    urls = list(dict.fromkeys(urls))
    urls.sort(key=lambda u: u.lower().split("?")[0].endswith(".pdf"))
    return urls[:limit]


def _strip_front_matter(text: str) -> str:
    """Drop title page / TOC boilerplate so the writer sees real content."""
    if len(text) < 500:
        return text
    markers = [
        "Executive summary",
        "Recent economic developments",
        "Introduction",
        "Key findings",
    ]
    for marker in markers:
        idx = text.find(marker)
        if 200 < idx < len(text) - 500:
            return text[idx:]
    return text


def _is_binary_garbage(text: str) -> bool:
    """Detect raw PDF bytes or other binary junk that slipped through."""
    head = text.lstrip()[:500]
    return head.startswith("%PDF") or "\x00" in head


def _tool_was_called(messages: list) -> bool:
    """True if any ToolMessage appears in the agent's message trace."""
    return any(type(m).__name__ == "ToolMessage" for m in messages)


def run_research_pipeline(topic: str) -> dict:
    state = {}

    # ---------------------------------------------------------------- step 1
    print("\n" + "=" * 50)
    print("step 1 - search agent is working ...")
    print("=" * 50)

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages": [("user",
            f"Use your search tool to find recent, reliable and detailed information "
            f"about: {topic}. Return the actual search results with URLs."
        )]
    })
    state["search_results"] = _to_text(search_result["messages"][-1].content)
    print("\nSearch results:\n", state["search_results"])

    # ---------------------------------------------------------------- step 2
    print("\n" + "=" * 50)
    print("step 2 - scraper is working ...")
    print("=" * 50)

    urls = _extract_urls(state["search_results"])
    if not urls:
        raise RuntimeError("No URLs found in search results; cannot scrape.")

    # Prefer non-PDF URLs when available
    non_pdf = [u for u in urls if not u.lower().split("?")[0].endswith(".pdf")]
    candidates = non_pdf if non_pdf else urls
    url_list = "\n".join(f"{i + 1}. {u}" for i, u in enumerate(candidates))

    reader_agent = build_reader_agent()
    read_result = reader_agent.invoke({
        "messages": [("user",
            f"Prefer .html or .txt URLs over .pdf when both are available. "
            f"You MUST call the scrape_url tool on exactly one URL from the list "
            f"below that best matches the topic '{topic}'. Do not answer from "
            f"memory - return the tool output verbatim.\n\nURLs:\n{url_list}"
        )]
    })

    scraped = _to_text(read_result["messages"][-1].content)

    if not _tool_was_called(read_result["messages"]):
        print("WARNING: scrape_url tool was not called by the reader agent.")
        scraped = ""
    elif _is_binary_garbage(scraped):
        print("WARNING: scraper returned binary data (PDF not parsed). "
              "Install pypdf or skip this URL.")
        scraped = ""
    else:
        scraped = _strip_front_matter(scraped)
        if len(scraped.strip()) < 200:
            print("WARNING: scraped content is suspiciously short; "
                  "writer will rely on search results only.")
            scraped = ""

    state["scraped_content"] = scraped
    print("\nScraped content:\n", state["scraped_content"] or "(empty)")

    # ---------------------------------------------------------------- step 3
    print("\n" + "=" * 50)
    print("step 3 - writer is drafting ...")
    print("=" * 50)

    research_combined = f"SEARCH RESULTS:\n{state['search_results']}"
    if state["scraped_content"].strip():
        research_combined += (
            f"\n\nDETAILED SCRAPED CONTENT:\n{state['scraped_content']}"
        )

    state["report"] = writing_chain.invoke({
        "topic": topic,
        "research": research_combined,
    })
    print("\nDraft report:\n", state["report"])

    # ---------------------------------------------------------------- step 4
    print("\n" + "=" * 50)
    print("step 4 - critic is reviewing ...")
    print("=" * 50)

    state["feedback"] = critic_chain.invoke({
        "topic": topic,
        "research": research_combined,
        "draft": state["report"],
    })
    print("\nCritic feedback:\n", state["feedback"])

    return state