import json
import io
import sys
from unittest.mock import patch
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Ensure project root is in path
PROJECT_ROOT = Path.cwd().resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from apps.common.paths import ensure_apps_in_path  # noqa: E402

ensure_apps_in_path()

from agents.retriever.retriever_server import (  # noqa: E402
    retrieve_news,
    fetch_financials_cmd,
    main,
    DISPATCH,
)


class TestNormalizePeople:
    """Tests for normalize_people utility function"""

    def test_normalize_people_single_person(self):
        """Test normalizing single person name"""
        from agents.retriever.run import normalize_people

        result = normalize_people("Elon Musk")
        assert result == ["Elon Musk"]

    def test_normalize_people_multiple_people(self):
        """Test normalizing multiple comma-separated names"""
        from agents.retriever.run import normalize_people

        result = normalize_people("Elon Musk, Jensen Huang, Tim Cook")
        assert result == ["Elon Musk", "Jensen Huang", "Tim Cook"]

    def test_normalize_people_with_extra_spaces(self):
        """Test normalizing with extra whitespace"""
        from agents.retriever.run import normalize_people

        result = normalize_people("  Elon Musk  ,  Jensen Huang  ")
        assert result == ["Elon Musk", "Jensen Huang"]

    def test_normalize_people_empty_string(self):
        """Test normalizing empty string"""
        from agents.retriever.run import normalize_people

        result = normalize_people("")
        assert result == []

    def test_normalize_people_with_empty_entries(self):
        """Test normalizing with empty comma-separated entries"""
        from agents.retriever.run import normalize_people

        result = normalize_people("Elon Musk, , Jensen Huang")
        assert result == ["Elon Musk", "Jensen Huang"]


class TestRetrieveNews:
    """Tests for retrieve_news function"""

    def test_retrieve_news_success(self):
        """Test successful news retrieval"""
        params = {
            "people": "Elon Musk",
            "source": "google",
            "limit": 5,
            "debug": False,
        }

        mock_results = {
            "articles": [
                {
                    "person": "Elon Musk",
                    "title": "Test Article",
                    "url": "https://example.com",
                    "content": "Test content",
                }
            ],
            "profiles": [],
        }

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            result = retrieve_news(params)

            assert "results" in result
            assert "source" in result
            assert "retrieved_at" in result
            assert result["source"] == "google"
            assert result["results"] == mock_results
            mock_run.assert_called_once()

    def test_retrieve_news_default_parameters(self):
        """Test retrieve_news with default parameters"""
        params = {"people": "Tim Cook"}

        mock_results = {"articles": [], "profiles": []}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            result = retrieve_news(params)

            # Verify run_ingestion was called with defaults
            call_args = mock_run.call_args
            assert call_args[1]["people"] == ["Tim Cook"]
            assert call_args[1]["source"] == "all"
            assert result["source"] == "all"

    def test_retrieve_news_multiple_people(self):
        """Test retrieve_news with multiple people"""
        params = {"people": "Elon Musk, Jensen Huang, Tim Cook", "limit": 10}

        mock_results = {"articles": [{"title": "Test"}], "profiles": []}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            retrieve_news(params)

            call_args = mock_run.call_args
            assert len(call_args[1]["people"]) == 3
            assert "Elon Musk" in call_args[1]["people"]
            assert "Jensen Huang" in call_args[1]["people"]
            assert "Tim Cook" in call_args[1]["people"]

    def test_retrieve_news_with_debug_flag(self):
        """Test retrieve_news with debug enabled"""
        params = {"people": "Elon Musk", "debug": True}

        mock_results = {"articles": [], "profiles": []}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            retrieve_news(params)

            call_args = mock_run.call_args
            assert call_args[1]["debug"] is True

    def test_retrieve_news_with_no_filter(self):
        """Test retrieve_news with no_filter option"""
        params = {"people": "Elon Musk", "no_filter": True}

        mock_results = {"articles": [], "profiles": []}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            retrieve_news(params)

            call_args = mock_run.call_args
            assert call_args[1]["no_filter"] is True

    def test_retrieve_news_exception_handling(self):
        """Test retrieve_news handles exceptions gracefully"""
        params = {"people": "Test Person"}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.side_effect = Exception("Network error")

            result = retrieve_news(params)

            assert "error" in result
            assert "retrieval failed" in result["error"]
            assert "Network error" in result["error"]

    def test_retrieve_news_empty_people(self):
        """Test retrieve_news with empty people parameter"""
        params = {"people": ""}

        mock_results = {"articles": [], "profiles": []}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            retrieve_news(params)

            call_args = mock_run.call_args
            assert call_args[1]["people"] == []

    def test_retrieve_news_with_custom_source(self):
        """Test retrieve_news with custom news source"""
        params = {"people": "Elon Musk", "source": "bing"}

        mock_results = {"articles": [], "profiles": []}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            result = retrieve_news(params)

            assert result["source"] == "bing"
            call_args = mock_run.call_args
            assert call_args[1]["source"] == "bing"

    def test_retrieve_news_retrieved_at_format(self):
        """Test that retrieved_at is in ISO format"""
        params = {"people": "Test"}

        mock_results = {"articles": [], "profiles": []}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            result = retrieve_news(params)

            # Verify ISO format timestamp
            assert "retrieved_at" in result
            # Should be parseable as datetime
            parsed = datetime.fromisoformat(
                result["retrieved_at"].replace("Z", "+00:00")
            )
            assert isinstance(parsed, datetime)


class TestFetchFinancialsCmd:
    """Tests for fetch_financials_cmd function"""

    def test_fetch_financials_success(self):
        """Test successful financial data retrieval"""
        params = {"symbol": "AAPL"}

        mock_financial_data = {
            "symbol": "AAPL",
            "price": 150.0,
            "market_cap": "2.5T",
        }

        with patch("agents.retriever.retriever_server.fetch_financials") as mock_fetch:
            mock_fetch.return_value = mock_financial_data

            result = fetch_financials_cmd(params)

            assert "results" in result
            assert len(result["results"]) == 1
            assert result["results"][0]["symbol"] == "AAPL"
            assert result["results"][0]["data"] == mock_financial_data
            assert "retrieved_at" in result["results"][0]
            mock_fetch.assert_called_once_with("AAPL")

    def test_fetch_financials_missing_symbol(self):
        """Test fetch_financials with missing symbol parameter"""
        params = {}

        result = fetch_financials_cmd(params)

        assert "error" in result
        assert "Missing required parameter: symbol" in result["error"]

    def test_fetch_financials_none_symbol(self):
        """Test fetch_financials with None symbol"""
        params = {"symbol": None}

        result = fetch_financials_cmd(params)

        assert "error" in result
        assert "Missing required parameter: symbol" in result["error"]

    def test_fetch_financials_empty_symbol(self):
        """Test fetch_financials with empty string symbol"""
        params = {"symbol": ""}

        result = fetch_financials_cmd(params)

        assert "error" in result
        assert "Missing required parameter: symbol" in result["error"]

    def test_fetch_financials_exception_handling(self):
        """Test fetch_financials handles exceptions gracefully"""
        params = {"symbol": "INVALID"}

        with patch("agents.retriever.retriever_server.fetch_financials") as mock_fetch:
            mock_fetch.side_effect = Exception("API error")

            result = fetch_financials_cmd(params)

            assert "error" in result
            assert "financial fetch failed" in result["error"]
            assert "API error" in result["error"]

    def test_fetch_financials_none_response(self):
        """Test fetch_financials when API returns None"""
        params = {"symbol": "AAPL"}

        with patch("agents.retriever.retriever_server.fetch_financials") as mock_fetch:
            mock_fetch.return_value = None

            result = fetch_financials_cmd(params)

            # Should fallback to empty dict
            assert "results" in result
            assert result["results"][0]["data"] == {}

    def test_fetch_financials_various_symbols(self):
        """Test fetch_financials with various stock symbols"""
        symbols = ["AAPL", "TSLA", "MSFT", "GOOGL", "AMZN"]

        for symbol in symbols:
            params = {"symbol": symbol}
            mock_data = {"symbol": symbol, "price": 100.0}

            with patch(
                "agents.retriever.retriever_server.fetch_financials"
            ) as mock_fetch:
                mock_fetch.return_value = mock_data

                result = fetch_financials_cmd(params)

                assert result["results"][0]["symbol"] == symbol
                mock_fetch.assert_called_once_with(symbol)

    def test_fetch_financials_retrieved_at_format(self):
        """Test that retrieved_at is in ISO format"""
        params = {"symbol": "AAPL"}

        with patch("agents.retriever.retriever_server.fetch_financials") as mock_fetch:
            mock_fetch.return_value = {"data": "test"}

            result = fetch_financials_cmd(params)

            # Verify ISO format timestamp
            retrieved_at = result["results"][0]["retrieved_at"]
            parsed = datetime.fromisoformat(retrieved_at.replace("Z", "+00:00"))
            assert isinstance(parsed, datetime)


class TestDispatch:
    """Tests for DISPATCH dictionary"""

    def test_dispatch_has_retrieve_news(self):
        """Test that DISPATCH contains retrieve_news method"""
        assert "retrieve_news" in DISPATCH
        assert callable(DISPATCH["retrieve_news"])

    def test_dispatch_has_fetch_financials(self):
        """Test that DISPATCH contains fetch_financials method"""
        assert "fetch_financials" in DISPATCH
        assert callable(DISPATCH["fetch_financials"])

    def test_dispatch_method_count(self):
        """Test that DISPATCH has expected number of methods"""
        assert len(DISPATCH) == 2

    def test_dispatch_retrieve_news_callable(self):
        """Test that retrieve_news in DISPATCH is the correct function"""
        assert DISPATCH["retrieve_news"] == retrieve_news

    def test_dispatch_fetch_financials_callable(self):
        """Test that fetch_financials in DISPATCH is the correct function"""
        assert DISPATCH["fetch_financials"] == fetch_financials_cmd


class TestMain:
    """Tests for main() function - stdin/stdout communication"""

    def test_main_retrieve_news_success(self, monkeypatch):
        """Test main() with successful retrieve_news call"""
        input_data = {
            "method": "retrieve_news",
            "params": {"people": "Elon Musk", "limit": 5},
        }

        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(input_data)))

        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        mock_results = {"articles": [{"title": "Test"}], "profiles": []}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            main()

            output_lines = captured_output.getvalue().strip().split("\n")
            output = json.loads(output_lines[0])

            assert "results" in output
            assert "source" in output
            assert "retrieved_at" in output

    def test_main_fetch_financials_success(self, monkeypatch):
        """Test main() with successful fetch_financials call"""
        input_data = {"method": "fetch_financials", "params": {"symbol": "AAPL"}}

        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(input_data)))

        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        mock_data = {"symbol": "AAPL", "price": 150.0}

        with patch("agents.retriever.retriever_server.fetch_financials") as mock_fetch:
            mock_fetch.return_value = mock_data

            main()

            output_lines = captured_output.getvalue().strip().split("\n")
            output = json.loads(output_lines[0])

            assert "results" in output
            assert output["results"][0]["symbol"] == "AAPL"

    def test_main_unknown_method(self, monkeypatch):
        """Test main() with unknown method"""
        input_data = {"method": "unknown_method", "params": {}}

        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(input_data)))

        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        main()

        output_lines = captured_output.getvalue().strip().split("\n")
        output = json.loads(output_lines[0])

        assert "error" in output
        assert output["error"] == "unknown method"

    def test_main_empty_line_handling(self, monkeypatch):
        """Test main() skips empty lines"""
        input_data = "\n\n\n"

        monkeypatch.setattr("sys.stdin", io.StringIO(input_data))

        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        main()

        # Should produce no output for empty lines
        assert captured_output.getvalue() == ""

    def test_main_invalid_json(self, monkeypatch):
        """Test main() handles invalid JSON gracefully"""
        input_data = "{ invalid json"

        monkeypatch.setattr("sys.stdin", io.StringIO(input_data))

        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        main()

        output_lines = captured_output.getvalue().strip().split("\n")
        output = json.loads(output_lines[0])

        assert "error" in output

    def test_main_multiple_requests(self, monkeypatch):
        """Test main() handles multiple requests"""
        requests = [
            {"method": "fetch_financials", "params": {"symbol": "AAPL"}},
            {"method": "fetch_financials", "params": {"symbol": "TSLA"}},
        ]

        input_data = "\n".join(json.dumps(req) for req in requests)

        monkeypatch.setattr("sys.stdin", io.StringIO(input_data))

        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        with patch("agents.retriever.retriever_server.fetch_financials") as mock_fetch:
            mock_fetch.return_value = {"data": "test"}

            main()

            output_lines = captured_output.getvalue().strip().split("\n")
            assert len(output_lines) == 2

            for line in output_lines:
                output = json.loads(line)
                assert "results" in output

    def test_main_exception_in_method(self, monkeypatch):
        """Test main() handles exceptions in method execution"""
        input_data = {"method": "retrieve_news", "params": {"people": "Test"}}

        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(input_data)))

        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.side_effect = Exception("Test error")

            main()

            output_lines = captured_output.getvalue().strip().split("\n")
            output = json.loads(output_lines[0])

            assert "error" in output
            assert "retrieval failed" in output["error"]

    def test_main_missing_params(self, monkeypatch):
        """Test main() with missing params field"""
        input_data = {"method": "fetch_financials"}  # No params

        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(input_data)))

        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        main()

        output_lines = captured_output.getvalue().strip().split("\n")
        output = json.loads(output_lines[0])

        # Should handle missing params with default empty dict
        assert "error" in output
        assert "Missing required parameter: symbol" in output["error"]

    def test_main_whitespace_only_line(self, monkeypatch):
        """Test main() skips whitespace-only lines"""
        input_data = "   \n\t\n   \n"

        monkeypatch.setattr("sys.stdin", io.StringIO(input_data))

        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        main()

        assert captured_output.getvalue() == ""


class TestIntegration:
    """Integration tests for retriever server"""

    def test_full_workflow_retrieve_news(self, monkeypatch):
        """Test complete workflow from stdin to stdout for news retrieval"""
        input_request = json.dumps(
            {"method": "retrieve_news", "params": {"people": "Elon Musk", "limit": 5}}
        )

        monkeypatch.setattr("sys.stdin", io.StringIO(input_request))
        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        mock_results = {
            "articles": [
                {
                    "person": "Elon Musk",
                    "title": "Test Article",
                    "url": "https://test.com",
                    "content": "Test content",
                    "publish_date": "2025-11-03T00:00:00Z",
                }
            ],
            "profiles": [],
        }

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            main()

            output = json.loads(captured_output.getvalue().strip())

            assert output["results"] == mock_results
            assert "retrieved_at" in output
            assert output["source"] == "all"

    def test_full_workflow_fetch_financials(self, monkeypatch):
        """Test complete workflow from stdin to stdout for financial data"""
        input_request = json.dumps(
            {"method": "fetch_financials", "params": {"symbol": "AAPL"}}
        )

        monkeypatch.setattr("sys.stdin", io.StringIO(input_request))
        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        mock_data = {
            "symbol": "AAPL",
            "company_name": "Apple Inc.",
            "price": 150.0,
            "market_cap": "2.5T",
        }

        with patch("agents.retriever.retriever_server.fetch_financials") as mock_fetch:
            mock_fetch.return_value = mock_data

            main()

            output = json.loads(captured_output.getvalue().strip())

            assert len(output["results"]) == 1
            assert output["results"][0]["symbol"] == "AAPL"
            assert output["results"][0]["data"] == mock_data
            assert "retrieved_at" in output["results"][0]

    def test_error_recovery_continue_processing(self, monkeypatch):
        """Test that server continues processing after an error"""
        requests = [
            {"method": "unknown_method", "params": {}},  # Will error
            {
                "method": "fetch_financials",
                "params": {"symbol": "AAPL"},
            },  # Will succeed
        ]

        input_data = "\n".join(json.dumps(req) for req in requests)

        monkeypatch.setattr("sys.stdin", io.StringIO(input_data))
        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        with patch("agents.retriever.retriever_server.fetch_financials") as mock_fetch:
            mock_fetch.return_value = {"data": "test"}

            main()

            output_lines = captured_output.getvalue().strip().split("\n")
            assert len(output_lines) == 2

            # First should be error
            error_output = json.loads(output_lines[0])
            assert "error" in error_output

            # Second should be success
            success_output = json.loads(output_lines[1])
            assert "results" in success_output


class TestEdgeCases:
    """Tests for edge cases and boundary conditions"""

    def test_retrieve_news_special_characters_in_name(self):
        """Test retrieve_news with special characters in person name"""
        params = {"people": "O'Brien, José García"}

        mock_results = {"articles": [], "profiles": []}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            retrieve_news(params)

            call_args = mock_run.call_args
            assert len(call_args[1]["people"]) == 2

    def test_retrieve_news_very_long_person_list(self):
        """Test retrieve_news with many people"""
        people_list = ", ".join([f"Person {i}" for i in range(100)])
        params = {"people": people_list}

        mock_results = {"articles": [], "profiles": []}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            retrieve_news(params)

            call_args = mock_run.call_args
            assert len(call_args[1]["people"]) == 100

    def test_fetch_financials_lowercase_symbol(self):
        """Test fetch_financials with lowercase symbol"""
        params = {"symbol": "aapl"}

        with patch("agents.retriever.retriever_server.fetch_financials") as mock_fetch:
            mock_fetch.return_value = {"symbol": "AAPL"}

            fetch_financials_cmd(params)

            # Should pass through as-is
            mock_fetch.assert_called_once_with("aapl")

    def test_fetch_financials_symbol_with_special_chars(self):
        """Test fetch_financials with symbols containing special characters"""
        params = {"symbol": "BRK.B"}

        with patch("agents.retriever.retriever_server.fetch_financials") as mock_fetch:
            mock_fetch.return_value = {"symbol": "BRK.B"}

            result = fetch_financials_cmd(params)

            assert result["results"][0]["symbol"] == "BRK.B"

    def test_main_very_large_response(self, monkeypatch):
        """Test main() handles large response data"""
        input_data = {"method": "retrieve_news", "params": {"people": "Test"}}

        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(input_data)))
        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        # Create large response
        large_articles = [
            {
                "person": "Test",
                "title": f"Article {i}",
                "content": "x" * 10000,
                "url": f"https://test.com/{i}",
            }
            for i in range(100)
        ]

        mock_results = {"articles": large_articles, "profiles": []}

        with patch("agents.retriever.retriever_server.run_ingestion") as mock_run:
            mock_run.return_value = mock_results

            main()

            output = json.loads(captured_output.getvalue().strip())
            assert len(output["results"]["articles"]) == 100
