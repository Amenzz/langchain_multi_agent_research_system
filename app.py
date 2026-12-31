import streamlit as st
from src.pipelines.pipeline import run_research_pipeline

st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Multi-Agent Research System")
st.caption("Search → Scrape → Write → Critique, powered by LangChain agents")

# -------------- sidebar
with st.sidebar:
    st.header("Settings")
    topic = st.text_input(
        "Research topic",
        placeholder="e.g. The Ethiopian economy in 2026",
        help="Enter the topic you want the agents to research.",
    )
    run_btn = st.button("Run research", type="primary", use_container_width=True)

    st.divider()
    st.markdown(
        """
        **Pipeline steps**
        1. 🔎 Search agent finds sources
        2. 📄 Reader agent scrapes a page
        3. ✍️ Writer drafts the report
        4. 🧐 Critic reviews the draft
        """
    )

# --------------- main
if run_btn:
    if not topic.strip():
        st.warning("Please enter a research topic first.")
        st.stop()

    progress = st.progress(0, text="Starting pipeline...")
    status = st.empty()

    with st.spinner("Agents are working..."):
        try:
            status.info("Step 1/4 — search agent is working...")
            progress.progress(10, text="Searching for sources...")

            state = run_research_pipeline(topic)

            progress.progress(100, text="Done")
            status.success("Research pipeline completed.")

        except Exception as e:
            progress.empty()
            status.error(f"Pipeline failed: {e}")
            st.exception(e)
            st.stop()

    st.divider()

    # -------------- results
    tab_report, tab_feedback, tab_sources, tab_scraped, tab_raw = st.tabs(
        ["📝 Report", "🧐 Critic Feedback", "🔗 Search Results", "📄 Scraped Content", "🧾 Raw State"]
    )

    with tab_report:
        report = state.get("report", "")
        st.markdown(report if isinstance(report, str) else str(report))
        st.download_button(
            "Download report (.md)",
            data=report if isinstance(report, str) else str(report),
            file_name=f"report_{topic[:40].replace(' ', '_')}.md",
            mime="text/markdown",
        )

    with tab_feedback:
        feedback = state.get("feedback", "")
        st.markdown(feedback if isinstance(feedback, str) else str(feedback))
        st.download_button(
            "Download feedback (.md)",
            data=feedback if isinstance(feedback, str) else str(feedback),
            file_name=f"feedback_{topic[:40].replace(' ', '_')}.md",
            mime="text/markdown",
        )

    with tab_sources:
        st.subheader("Search results")
        st.text(state.get("search_results", "(none)"))
        st.download_button(
            "Download search results (.txt)",
            data=str(state.get("search_results", "")),
            file_name="search_results.txt",
            mime="text/plain",
        )

    with tab_scraped:
        scraped = state.get("scraped_content", "")
        if scraped and scraped.strip():
            st.text(scraped)
        else:
            st.info("No usable scraped content — the writer relied on search results only.")

    with tab_raw:
        st.json({k: (v if isinstance(v, str) else str(v)) for k, v in state.items()})

else:
    st.info("Enter a topic in the sidebar and click **Run research** to start.")