# FILE: clarityagent/src/clarityagent/utils/llm_fallback.py

from langchain_core.language_models.llms import BaseLLM
from typing import Any, List, Optional
from langchain_core.callbacks import CallbackManagerForLLMRun
import litellm
from datetime import datetime, timedelta
from clarityagent.logger import AuditLogger

class StatefulFailoverLLM(BaseLLM):
    """
    A stateful LLM wrapper that tries a primary LLM and falls back to a
    secondary LLM during a "cooldown" period after a failure.
    """
    primary_llm: BaseLLM
    fallback_llm: BaseLLM
    audit_logger: AuditLogger
    cooldown_duration: timedelta = timedelta(seconds=60)

    _last_failure_time: Optional[datetime] = None
    _is_in_cooldown: bool = False

    # --- FIX: Implement the required _generate method ---
    # LangChain's BaseLLM requires this abstract method to be implemented.
    # We can simply have it call our existing _call logic.
    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        # This implementation handles a single prompt at a time, which is
        # how CrewAI typically uses it.
        return self._call(prompts[0], stop, run_manager, **kwargs)

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        if self._is_in_cooldown and self._last_failure_time:
            if (datetime.now() - self._last_failure_time) < self.cooldown_duration:
                self.audit_logger.log(('NOTE', "Primary LLM is in cooldown. Using fallback.", "LLM Cooldown Active"))
                return self.fallback_llm.invoke(prompt, stop=stop, **kwargs)
            else:
                self.audit_logger.log(('NOTE', "Cooldown expired. Re-trying primary LLM.", "LLM Recovery"))
                self._is_in_cooldown = False
                self._last_failure_time = None

        try:
            result = self.primary_llm.invoke(prompt, stop=stop, **kwargs)
            if self._is_in_cooldown: # Success after a cooldown
                self.audit_logger.log(('NOTE', "Primary LLM has recovered.", "LLM Recovery"))
                self._is_in_cooldown = False
                self._last_failure_time = None
            return result
        except litellm.exceptions.InternalServerError as e:
            if "model is overloaded" in str(e).lower() or "503" in str(e):
                self.audit_logger.log(('ERROR', "Primary LLM overloaded. Activating cooldown.", "LLM Fallback Activated"))
                self._last_failure_time = datetime.now()
                self._is_in_cooldown = True
                return self.fallback_llm.invoke(prompt, stop=stop, **kwargs)
            else:
                raise e
        except Exception as e:
            self.audit_logger.log(('ERROR', f"Primary LLM failed ({type(e).__name__}). Activating cooldown.", "LLM Fallback Activated"))
            self._last_failure_time = datetime.now()
            self._is_in_cooldown = True
            return self.fallback_llm.invoke(prompt, stop=stop, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "stateful_failover_llm"