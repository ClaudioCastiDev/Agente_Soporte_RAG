"""Chat por consola con el agente.  Uso: python agent_main.py"""
from src.agent.support_agent import SupportAgent


def main() -> None:
    agent = SupportAgent()
    print("Agente de soporte listo. Escribe 'salir' para terminar.\n")
    while True:
        try:
            question = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"salir", "exit", "quit"}:
            break
        if not question:
            continue
        try:
            result = agent.ask(question, session_id="consola")
        except Exception as exc:  # error del proveedor, red, clave, etc.
            print(f"\nNo se pudo obtener respuesta ({type(exc).__name__}). Revisa el log de arriba e intenta de nuevo.\n")
            continue
        tools = ", ".join(result["tools_used"]) or "ninguna"
        print(f"\nAgente: {result['answer']}\n(herramientas: {tools} | {result['latency_ms']} ms)\n")


if __name__ == "__main__":
    main()