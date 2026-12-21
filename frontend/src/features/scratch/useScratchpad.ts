import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useRunScratch, type ProcessResult } from "@/shared/api";
import { readStored, writeStored } from "@/shared/lib/storage";
import { isScratchLanguage, LANGUAGES, type ScratchLanguage } from "./languages";

const CODE_KEY = "llm-lab:scratch:code";
const LANGUAGE_KEY = "llm-lab:scratch:language";

type Codes = Record<ScratchLanguage, string>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The saved code per language; any language never edited, or saved in a shape we do not know, gets its starter. */
function loadCodes(): Codes {
  const saved = readStored(CODE_KEY, isRecord) ?? {};
  const pick = (lang: ScratchLanguage) => {
    const code = Object.hasOwn(saved, lang) ? saved[lang] : undefined;
    return typeof code === "string" ? code : LANGUAGES[lang].starter;
  };
  return { python: pick("python"), cpp: pick("cpp") };
}

/** Free-form code per language, kept across reloads, run without touching progress. */
export function useScratchpad() {
  const [language, setLanguage] = useState<ScratchLanguage>(() => readStored(LANGUAGE_KEY, isScratchLanguage) ?? "python");
  const [codes, setCodes] = useState<Codes>(loadCodes);
  // Tagged with its language, so a run that ends after a switch is not shown under the other language.
  const [last, setLast] = useState<{ language: ScratchLanguage; result: ProcessResult } | null>(null);
  const run = useRunScratch();
  const { mutateAsync } = run;
  const inFlight = useRef(new Set<ScratchLanguage>());
  const latest = useRef({ language, codes });
  useLayoutEffect(() => {
    latest.current = { language, codes };
  });
  useEffect(() => {
    writeStored(CODE_KEY, codes);
    writeStored(LANGUAGE_KEY, language);
  }, [language, codes]);

  const edit = useCallback((code: string) => {
    setCodes((current) => ({ ...current, [latest.current.language]: code }));
  }, []);

  const execute = useCallback(() => {
    // Ctrl+Enter can fire again before React re-renders the busy button.
    const { language: lang, codes: current } = latest.current;
    if (inFlight.current.has(lang)) return;
    inFlight.current.add(lang);
    mutateAsync({ language: lang, code: current[lang] })
      .then((result) => {
        setLast({ language: lang, result });
      }, () => undefined) // the error is shown from the mutation's own state
      .finally(() => {
        inFlight.current.delete(lang);
      });
  }, [mutateAsync]);

  const reset = useCallback(() => {
    setCodes((current) => ({ ...current, [latest.current.language]: LANGUAGES[latest.current.language].starter }));
  }, []);


  return {
    language,
    code: codes[language],
    isStarter: codes[language] === LANGUAGES[language].starter,
    choose: setLanguage,
    edit,
    run: execute,
    reset,
    // The mutation is shared by both languages: show its state only under the language it ran.
    running: run.isPending && run.variables.language === language,
    error: run.variables?.language === language ? run.error : null,
    last: last?.language === language ? last.result : null,
  };
}
