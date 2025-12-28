"""
Comprehensive evaluation script for the stock analysis system.

This script assesses system quality using quantitative metrics and LLM-as-judge
qualitative evaluation, as specified in CLAUDE.md.

Usage:
    # Start LangGraph server first: langgraph dev
    # Then run evaluation:
    uv run python examples/evaluate_system.py
"""

import asyncio
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

from stock_analysis.orchestrator import stock_analysis
from stock_analysis.utils.config import get_config


class SystemEvaluator:
    """
    Evaluates the stock analysis system against quality thresholds.

    Implements both quantitative metrics (execution time, source quality) and
    qualitative LLM-as-judge assessment of synthesis quality using Claude.
    """

    # Authoritative financial domains for source quality assessment
    AUTHORITATIVE_DOMAINS = {
        "finance.yahoo.com",
        "yahoo.com",
        "wsj.com",
        "finance.google.com",
        "bloomberg.com",
        "reuters.com",
        "sec.gov",
        "marketwatch.com",
        "seekingalpha.com",
        "fool.com",
        "morningstar.com",
        "cnbc.com",
        "barrons.com",
        "ft.com",
        "investopedia.com",
    }

    def __init__(self, query: str):
        """
        Initialize evaluator with a test query.

        Args:
            query: Stock analysis query to evaluate (e.g., "Analyze Microsoft stock")
        """
        self.query = query
        self.results: Dict[str, Any] = {}
        self.start_time: float = 0
        self.end_time: float = 0
        self.config = get_config()

        # Initialize LLM for evaluation (use default model - Sonnet for quality assessment)
        self.eval_llm = ChatAnthropic(
            model=self.config.default_model,
            api_key=self.config.anthropic_api_key,
            temperature=0.3,  # Lower temperature for more consistent evaluation
            max_tokens=2048,
        )

    async def run_analysis(self) -> Dict[str, Any]:
        """
        Execute the stock analysis and capture results.

        Returns:
            Analysis result with messages and metadata
        """
        print(f"\n{'='*80}")
        print(f"RUNNING EVALUATION")
        print(f"{'='*80}")
        print(f"Query: {self.query}")
        print(f"Start time: {datetime.now().isoformat()}\n")

        self.start_time = time.time()

        try:
            result = await stock_analysis.ainvoke({
                "messages": [{"role": "user", "content": self.query}]
            })

            self.end_time = time.time()

            print(f"\n✅ Analysis completed in {self.end_time - self.start_time:.2f}s\n")

            return result

        except Exception as e:
            self.end_time = time.time()
            print(f"\n❌ Analysis failed after {self.end_time - self.start_time:.2f}s")
            print(f"Error: {str(e)}\n")
            raise

    def extract_sources(self, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract sources from analysis result.

        Args:
            result: Analysis result containing messages

        Returns:
            List of source dictionaries with metadata
        """
        sources = []
        seen_urls = set()  # Deduplicate sources

        # Parse messages for source citations
        for message in result.get("messages", []):
            content = getattr(message, "content", "")

            # Look for markdown links [title](url)
            link_pattern = r'\[([^\]]+)\]\(([^)]+)\)'
            matches = re.findall(link_pattern, str(content))

            for title, url in matches:
                # Skip if already seen
                if url in seen_urls:
                    continue

                seen_urls.add(url)

                # Extract domain
                domain_match = re.search(r'https?://(?:www\.)?([^/]+)', url)
                domain = domain_match.group(1) if domain_match else ""

                sources.append({
                    "title": title,
                    "url": url,
                    "domain": domain,
                })

        return sources

    def calculate_quantitative_metrics(
        self,
        result: Dict[str, Any],
        sources: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Calculate quantitative evaluation metrics.

        Metrics:
        - execution_time: End-to-end analysis duration
        - source_count: Number of sources retrieved
        - authoritative_source_percentage: % from trusted financial domains
        - has_sec_filing: Whether at least one SEC filing is present

        Args:
            result: Analysis result
            sources: Extracted sources

        Returns:
            Dictionary of quantitative metrics
        """
        execution_time = self.end_time - self.start_time
        source_count = len(sources)

        # Count authoritative sources
        authoritative_count = sum(
            1 for s in sources
            if any(domain in s["domain"] for domain in self.AUTHORITATIVE_DOMAINS)
        )

        authoritative_percentage = (
            (authoritative_count / source_count * 100) if source_count > 0 else 0
        )

        # Check for SEC filing
        has_sec_filing = any("sec.gov" in s["domain"] for s in sources)

        return {
            "execution_time_seconds": round(execution_time, 2),
            "source_count": source_count,
            "authoritative_source_percentage": round(authoritative_percentage, 2),
            "authoritative_source_count": authoritative_count,
            "has_sec_filing": has_sec_filing,
        }

    async def evaluate_synthesis_quality(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate synthesis quality using LLM-as-judge (Claude).

        Uses Claude to assess the analysis on 5 dimensions (1-5 scale):
        - accuracy: Correctness of information
        - completeness: Coverage of key topics
        - coherence: Logical flow and organization
        - relevance: Alignment with query intent
        - source_usage: Citation quality and integration

        Args:
            result: Analysis result

        Returns:
            Dictionary of quality scores with averages
        """
        # Extract final analysis
        final_message = result["messages"][-1]
        analysis_content = getattr(final_message, "content", "")

        print("\n" + "="*80)
        print("FINAL ANALYSIS OUTPUT")
        print("="*80)
        print(analysis_content)
        print("\n" + "="*80 + "\n")

        # Create LLM-as-judge evaluation prompt
        eval_prompt = f"""You are an expert evaluator of stock analysis reports. Your task is to assess the quality of the following stock analysis on five key dimensions.

**Original Query:** {self.query}

**Analysis to Evaluate:**
{analysis_content}

**Evaluation Dimensions:**

Rate each dimension on a scale of 1-5, where:
- 1 = Poor (major deficiencies)
- 2 = Below Average (significant issues)
- 3 = Average (acceptable but room for improvement)
- 4 = Good (meets expectations well)
- 5 = Excellent (exceptional quality)

**1. Accuracy (1-5):**
- Is the information factually correct?
- Are financial metrics accurately reported?
- Are there any misleading or incorrect statements?

**2. Completeness (1-5):**
- Does it cover all key aspects (fundamentals, technicals, risks)?
- Are important topics or data points missing?
- Is the analysis thorough enough for investment decision-making?

**3. Coherence (1-5):**
- Is the analysis well-organized and easy to follow?
- Do ideas flow logically from one to another?
- Is the structure clear (intro, body, conclusion)?

**4. Relevance (1-5):**
- Does it directly address the user's query?
- Is the analysis focused on pertinent information?
- Is there unnecessary or tangential content?

**5. Source Usage (1-5):**
- Are sources properly cited?
- Are the sources authoritative and credible?
- Is information well-integrated with proper attribution?

**Response Format:**
Provide your evaluation in the following exact format:

ACCURACY: [score]/5
Justification: [1-2 sentences]

COMPLETENESS: [score]/5
Justification: [1-2 sentences]

COHERENCE: [score]/5
Justification: [1-2 sentences]

RELEVANCE: [score]/5
Justification: [1-2 sentences]

SOURCE_USAGE: [score]/5
Justification: [1-2 sentences]

OVERALL_ASSESSMENT: [2-3 sentences summarizing strengths and weaknesses]
"""

        print("Running LLM-as-judge evaluation...")

        try:
            # Call Claude for evaluation
            response = await self.eval_llm.ainvoke([HumanMessage(content=eval_prompt)])
            eval_text = response.content

            print("\n" + "="*80)
            print("LLM-AS-JUDGE EVALUATION")
            print("="*80)
            print(eval_text)
            print("\n" + "="*80 + "\n")

            # Parse scores from response
            scores = self._parse_eval_scores(eval_text)

            # Calculate average
            dimension_scores = [
                scores["accuracy"],
                scores["completeness"],
                scores["coherence"],
                scores["relevance"],
                scores["source_usage"],
            ]
            average_score = sum(dimension_scores) / len(dimension_scores)

            return {
                "accuracy": scores["accuracy"],
                "completeness": scores["completeness"],
                "coherence": scores["coherence"],
                "relevance": scores["relevance"],
                "source_usage": scores["source_usage"],
                "average": round(average_score, 2),
                "llm_evaluation_text": eval_text,
                "note": "LLM-as-judge evaluation completed",
            }

        except Exception as e:
            print(f"⚠️ LLM-as-judge evaluation failed: {str(e)}")
            print("Returning placeholder scores for manual review")

            return {
                "accuracy": 0.0,
                "completeness": 0.0,
                "coherence": 0.0,
                "relevance": 0.0,
                "source_usage": 0.0,
                "average": 0.0,
                "note": f"LLM evaluation failed: {str(e)} - Manual review required",
                "error": str(e),
            }

    def _parse_eval_scores(self, eval_text: str) -> Dict[str, float]:
        """
        Parse evaluation scores from LLM response.

        Args:
            eval_text: LLM evaluation response text

        Returns:
            Dictionary mapping dimension names to scores
        """
        scores = {
            "accuracy": 0.0,
            "completeness": 0.0,
            "coherence": 0.0,
            "relevance": 0.0,
            "source_usage": 0.0,
        }

        # Pattern to match "DIMENSION: score/5"
        patterns = {
            "accuracy": r'ACCURACY:\s*(\d+(?:\.\d+)?)',
            "completeness": r'COMPLETENESS:\s*(\d+(?:\.\d+)?)',
            "coherence": r'COHERENCE:\s*(\d+(?:\.\d+)?)',
            "relevance": r'RELEVANCE:\s*(\d+(?:\.\d+)?)',
            "source_usage": r'SOURCE_USAGE:\s*(\d+(?:\.\d+)?)',
        }

        for dimension, pattern in patterns.items():
            match = re.search(pattern, eval_text, re.IGNORECASE)
            if match:
                try:
                    score = float(match.group(1))
                    # Ensure score is in valid range
                    scores[dimension] = max(1.0, min(5.0, score))
                except ValueError:
                    print(f"⚠️ Could not parse score for {dimension}, using 0.0")

        return scores

    def check_quality_thresholds(
        self,
        quantitative: Dict[str, Any],
        qualitative: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Check if metrics meet quality thresholds from CLAUDE.md.

        Thresholds:
        - Synthesis quality: ≥4.0 average, no dimension <3.5
        - Authoritative sources: ≥60%
        - SEC filing: Required for US public companies

        Args:
            quantitative: Quantitative metrics
            qualitative: Qualitative metrics

        Returns:
            Dictionary of threshold checks with pass/fail status
        """
        checks = {}

        # Synthesis quality thresholds
        avg_quality = qualitative.get("average", 0)
        min_dimension = min(
            qualitative.get("accuracy", 0),
            qualitative.get("completeness", 0),
            qualitative.get("coherence", 0),
            qualitative.get("relevance", 0),
            qualitative.get("source_usage", 0),
        ) if avg_quality > 0 else 0

        checks["synthesis_quality_avg"] = {
            "threshold": 4.0,
            "actual": avg_quality,
            "passed": avg_quality >= 4.0,
            "note": qualitative.get("note", ""),
        }

        checks["synthesis_quality_min"] = {
            "threshold": 3.5,
            "actual": min_dimension,
            "passed": min_dimension >= 3.5,
            "note": qualitative.get("note", ""),
        }

        # Authoritative sources threshold
        auth_pct = quantitative.get("authoritative_source_percentage", 0)
        checks["authoritative_sources"] = {
            "threshold": 60.0,
            "actual": auth_pct,
            "passed": auth_pct >= 60.0,
        }

        # SEC filing requirement
        has_sec = quantitative.get("has_sec_filing", False)
        checks["sec_filing_present"] = {
            "threshold": True,
            "actual": has_sec,
            "passed": has_sec,
        }

        # Overall pass/fail
        all_passed = all(check["passed"] for check in checks.values())
        checks["overall"] = {
            "passed": all_passed,
            "summary": "PASS" if all_passed else "FAIL",
        }

        return checks

    def generate_reports(
        self,
        quantitative: Dict[str, Any],
        qualitative: Dict[str, Any],
        threshold_checks: Dict[str, Any],
        sources: List[Dict[str, Any]],
    ) -> None:
        """
        Generate evaluation report files.

        Creates:
        - evaluation_report.md: Human-readable detailed report
        - evaluation_data.json: Machine-readable raw data
        - EVALUATION_SUMMARY.md: Comprehensive analysis
        - EVALUATION_QUICKSTART.md: Quick reference and action items

        Args:
            quantitative: Quantitative metrics
            qualitative: Qualitative metrics
            threshold_checks: Threshold check results
            sources: Extracted sources
        """
        timestamp = datetime.now().isoformat()

        # evaluation_data.json - Machine-readable data
        evaluation_data = {
            "timestamp": timestamp,
            "query": self.query,
            "quantitative_metrics": quantitative,
            "qualitative_metrics": qualitative,
            "threshold_checks": threshold_checks,
            "sources": sources,
        }

        with open("evaluation_data.json", "w") as f:
            json.dump(evaluation_data, f, indent=2)

        print(f"✅ Generated: evaluation_data.json")

        # evaluation_report.md - Detailed report
        report_md = f"""# Stock Analysis System Evaluation Report

**Generated:** {timestamp}
**Query:** {self.query}

## Executive Summary

**Overall Status:** {threshold_checks['overall']['summary']}

## Quantitative Metrics

| Metric | Value |
|--------|-------|
| Execution Time | {quantitative['execution_time_seconds']}s |
| Source Count | {quantitative['source_count']} |
| Authoritative Sources | {quantitative['authoritative_source_count']} ({quantitative['authoritative_source_percentage']}%) |
| SEC Filing Present | {'✅ Yes' if quantitative['has_sec_filing'] else '❌ No'} |

## Qualitative Metrics (LLM-as-Judge using {self.config.default_model})

**Status:** {qualitative.get('note', 'Evaluation completed')}

| Dimension | Score (1-5) | Status |
|-----------|-------------|--------|
| Accuracy | {qualitative['accuracy']:.1f} | {'✅' if qualitative['accuracy'] >= 3.5 else '⚠️'} |
| Completeness | {qualitative['completeness']:.1f} | {'✅' if qualitative['completeness'] >= 3.5 else '⚠️'} |
| Coherence | {qualitative['coherence']:.1f} | {'✅' if qualitative['coherence'] >= 3.5 else '⚠️'} |
| Relevance | {qualitative['relevance']:.1f} | {'✅' if qualitative['relevance'] >= 3.5 else '⚠️'} |
| Source Usage | {qualitative['source_usage']:.1f} | {'✅' if qualitative['source_usage'] >= 3.5 else '⚠️'} |
| **Average** | **{qualitative['average']:.1f}** | {'✅' if qualitative['average'] >= 4.0 else '⚠️'} |

### LLM Evaluator Assessment

```
{qualitative.get('llm_evaluation_text', 'Not available')}
```

## Threshold Checks

### Synthesis Quality (Average)
- **Threshold:** ≥{threshold_checks['synthesis_quality_avg']['threshold']}
- **Actual:** {threshold_checks['synthesis_quality_avg']['actual']:.1f}
- **Status:** {'✅ PASS' if threshold_checks['synthesis_quality_avg']['passed'] else '❌ FAIL'}

### Synthesis Quality (Minimum Dimension)
- **Threshold:** ≥{threshold_checks['synthesis_quality_min']['threshold']}
- **Actual:** {threshold_checks['synthesis_quality_min']['actual']:.1f}
- **Status:** {'✅ PASS' if threshold_checks['synthesis_quality_min']['passed'] else '❌ FAIL'}

### Authoritative Sources
- **Threshold:** ≥{threshold_checks['authoritative_sources']['threshold']}%
- **Actual:** {threshold_checks['authoritative_sources']['actual']:.1f}%
- **Status:** {'✅ PASS' if threshold_checks['authoritative_sources']['passed'] else '❌ FAIL'}

### SEC Filing Requirement
- **Threshold:** At least one SEC filing required
- **Actual:** {'Present' if threshold_checks['sec_filing_present']['actual'] else 'Missing'}
- **Status:** {'✅ PASS' if threshold_checks['sec_filing_present']['passed'] else '❌ FAIL'}

## Sources Retrieved

Total sources: {len(sources)}

"""

        # Add source list
        for i, source in enumerate(sources, 1):
            is_authoritative = any(
                domain in source['domain']
                for domain in self.AUTHORITATIVE_DOMAINS
            )
            auth_marker = "⭐" if is_authoritative else ""
            report_md += f"{i}. {auth_marker} [{source['title']}]({source['url']}) ({source['domain']})\n"

        report_md += f"""

## Recommendations

"""

        # Add recommendations based on failures
        if not threshold_checks['synthesis_quality_avg']['passed']:
            report_md += "- ⚠️ Improve synthesis quality - average score below 4.0\n"

        if not threshold_checks['synthesis_quality_min']['passed']:
            report_md += "- ⚠️ Address weak dimension(s) - minimum score below 3.5\n"

        if not threshold_checks['authoritative_sources']['passed']:
            report_md += "- ⚠️ Increase authoritative source usage - currently below 60%\n"

        if not threshold_checks['sec_filing_present']['passed']:
            report_md += "- ⚠️ Ensure SEC filings are retrieved for US public companies\n"

        if threshold_checks['overall']['passed']:
            report_md += "✅ All quality thresholds met - system performing as expected\n"

        with open("evaluation_report.md", "w") as f:
            f.write(report_md)

        print(f"✅ Generated: evaluation_report.md")

        # EVALUATION_SUMMARY.md - Comprehensive analysis
        summary_md = f"""# Evaluation Summary

**Date:** {timestamp}
**Query:** {self.query}
**Status:** {threshold_checks['overall']['summary']}

## Key Findings

### Performance
- Execution completed in **{quantitative['execution_time_seconds']}s**
- Retrieved **{quantitative['source_count']} sources**

### Quality
- **{quantitative['authoritative_source_percentage']:.1f}%** authoritative sources (threshold: ≥60%)
- SEC filing: {'✅ Present' if quantitative['has_sec_filing'] else '❌ Missing'}
- Synthesis quality average: **{qualitative['average']:.1f}/5.0** (threshold: ≥4.0)
- Minimum dimension score: **{threshold_checks['synthesis_quality_min']['actual']:.1f}/5.0** (threshold: ≥3.5)

### LLM-as-Judge Details
- **Model:** {self.config.default_model}
- **Temperature:** 0.3 (consistent evaluation)
- **Evaluation Status:** {qualitative.get('note', 'Completed')}

### Strengths
- Multi-agent architecture with deepagents framework
- Strategic programming approach (CLAUDE.md philosophy)
- Type-safe models with Pydantic
- Hybrid model approach for rate limit management

### Areas for Improvement
"""

        if not threshold_checks['overall']['passed']:
            summary_md += "\n#### Failed Thresholds:\n"
            for check_name, check_data in threshold_checks.items():
                if check_name != "overall" and not check_data.get("passed", True):
                    summary_md += f"- {check_name}: {check_data.get('actual', 'N/A')} (threshold: {check_data.get('threshold', 'N/A')})\n"
        else:
            summary_md += "\n✅ All quality thresholds met\n"

        summary_md += """

## Next Steps

1. Review detailed findings in `evaluation_report.md`
2. Examine raw data in `evaluation_data.json`
3. Address any failed threshold checks
4. Re-run evaluation after improvements
5. Update system documentation if needed

## References

- System architecture: `/src/stock_analysis/orchestrator/research_orchestrator.py`
- Quality standards: `CLAUDE.md`
- Evaluation framework: `examples/evaluate_system.py`
"""

        with open("EVALUATION_SUMMARY.md", "w") as f:
            f.write(summary_md)

        print(f"✅ Generated: EVALUATION_SUMMARY.md")

        # EVALUATION_QUICKSTART.md - Quick reference
        quickstart_md = f"""# Evaluation Quickstart

**Status:** {threshold_checks['overall']['summary']}
**Date:** {timestamp}

## Quick Metrics

| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| Execution Time | {quantitative['execution_time_seconds']}s | - | ℹ️ |
| Authoritative Sources | {quantitative['authoritative_source_percentage']:.1f}% | ≥60% | {'✅' if threshold_checks['authoritative_sources']['passed'] else '❌'} |
| SEC Filing | {'Present' if quantitative['has_sec_filing'] else 'Missing'} | Required | {'✅' if threshold_checks['sec_filing_present']['passed'] else '❌'} |
| Synthesis Quality Avg | {qualitative['average']:.1f} | ≥4.0 | {'✅' if threshold_checks['synthesis_quality_avg']['passed'] else '❌'} |
| Synthesis Quality Min | {threshold_checks['synthesis_quality_min']['actual']:.1f} | ≥3.5 | {'✅' if threshold_checks['synthesis_quality_min']['passed'] else '❌'} |

## Dimension Breakdown

| Dimension | Score | Status |
|-----------|-------|--------|
| Accuracy | {qualitative['accuracy']:.1f}/5 | {'✅' if qualitative['accuracy'] >= 3.5 else '⚠️'} |
| Completeness | {qualitative['completeness']:.1f}/5 | {'✅' if qualitative['completeness'] >= 3.5 else '⚠️'} |
| Coherence | {qualitative['coherence']:.1f}/5 | {'✅' if qualitative['coherence'] >= 3.5 else '⚠️'} |
| Relevance | {qualitative['relevance']:.1f}/5 | {'✅' if qualitative['relevance'] >= 3.5 else '⚠️'} |
| Source Usage | {qualitative['source_usage']:.1f}/5 | {'✅' if qualitative['source_usage'] >= 3.5 else '⚠️'} |

## Action Items

"""

        action_items = []

        if not threshold_checks['synthesis_quality_avg']['passed']:
            action_items.append("- [ ] Improve overall synthesis quality")

        if not threshold_checks['synthesis_quality_min']['passed']:
            action_items.append("- [ ] Address weak quality dimension(s)")

        if not threshold_checks['authoritative_sources']['passed']:
            action_items.append("- [ ] Increase authoritative source retrieval")

        if not threshold_checks['sec_filing_present']['passed']:
            action_items.append("- [ ] Ensure SEC filing retrieval for US companies")

        if not action_items:
            action_items.append("- [x] All thresholds met - system ready for production")

        quickstart_md += "\n".join(action_items)

        quickstart_md += """

## Files Generated

- `evaluation_report.md` - Detailed findings and recommendations
- `evaluation_data.json` - Raw data for programmatic analysis
- `EVALUATION_SUMMARY.md` - Comprehensive analysis and next steps
- `EVALUATION_QUICKSTART.md` - This file (quick reference)

## Re-run Evaluation

```bash
uv run python examples/evaluate_system.py
```
"""

        with open("EVALUATION_QUICKSTART.md", "w") as f:
            f.write(quickstart_md)

        print(f"✅ Generated: EVALUATION_QUICKSTART.md")


async def main():
    """Run system evaluation with Microsoft stock query."""

    # Test query as specified
    query = "Analyze microsoft stock and provide investment thesis"

    evaluator = SystemEvaluator(query)

    # Run analysis
    result = await evaluator.run_analysis()

    # Extract sources
    sources = evaluator.extract_sources(result)

    # Calculate metrics
    quantitative = evaluator.calculate_quantitative_metrics(result, sources)
    qualitative = await evaluator.evaluate_synthesis_quality(result)

    # Check thresholds
    threshold_checks = evaluator.check_quality_thresholds(quantitative, qualitative)

    # Generate reports
    print(f"\n{'='*80}")
    print("GENERATING EVALUATION REPORTS")
    print(f"{'='*80}\n")

    evaluator.generate_reports(quantitative, qualitative, threshold_checks, sources)

    print(f"\n{'='*80}")
    print("EVALUATION COMPLETE")
    print(f"{'='*80}")
    print(f"\nOverall Status: {threshold_checks['overall']['summary']}")
    print(f"\nReview generated files:")
    print("  - evaluation_report.md")
    print("  - evaluation_data.json")
    print("  - EVALUATION_SUMMARY.md")
    print("  - EVALUATION_QUICKSTART.md\n")


if __name__ == "__main__":
    asyncio.run(main())
