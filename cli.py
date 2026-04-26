import os
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt
from pipline import run_pipeline
from Query import query_rag, search_docs

console = Console()

def show_welcome():
    console.print(Panel.fit(
        "[bold cyan]Simple RAG CLI[/bold cyan]\n"
        "[italic]Showcasing PDF Processing, Local Embeddings, and ChromaDB Retrieval[/italic]",
        border_style="green"
    ))

def show_features():
    table = Table(title="Project Features")
    table.add_column("Feature", style="cyan")
    table.add_column("Implementation", style="magenta")
    
    table.add_row("PDF Extraction", "pypdf")
    table.add_row("Text Chunking", "LangChain RecursiveCharacterTextSplitter")
    table.add_row("Local Embeddings", "Sentence-Transformers (all-MiniLM-L6-v2)")
    table.add_row("Vector Database", "ChromaDB (Persistent)")
    table.add_row("LLM Integration", "Ollama (phi3:mini)")
    
    console.print(table)

def main():
    show_welcome()
    
    while True:
        console.print("\n[bold yellow]Menu:[/bold yellow]")
        console.print("1. [blue]Show Project Info[/blue]")
        console.print("2. [blue]Run Ingestion Pipeline[/blue] (Process PDFs in /document)")
        console.print("3. [blue]Semantic Search[/blue] (Find relevant snippets)")
        console.print("4. [blue]Ask a Question[/blue] (RAG Query with LLM)")
        console.print("5. [red]Exit[/red]")
        
        choice = Prompt.ask("Select an option", choices=["1", "2", "3", "4", "5"], default="1")
        
        if choice == "1":
            show_features()
        elif choice == "2":
            with console.status("[bold green]Running ingestion pipeline..."):
                try:
                    run_pipeline()
                    console.print("[bold green]Success![/bold green] Documents processed and stored in ChromaDB.")
                except Exception as e:
                    console.print(f"[bold red]Error:[/bold red] {e}")
        elif choice == "3":
            query = Prompt.ask("[bold cyan]Enter search terms[/bold cyan]")
            with console.status("[bold green]Searching..."):
                results = search_docs(query)
            
            if not results:
                console.print("[yellow]No relevant results found.[/yellow]")
            else:
                for i, res in enumerate(results):
                    console.print(Panel(
                        f"{res['content']}",
                        title=f"[bold cyan]Result {i+1} - Source: {res['source']} (Score: {res['score']:.2f})[/bold cyan]",
                        border_style="blue"
                    ))
        elif choice == "4":
            question = Prompt.ask("[bold cyan]Enter your question[/bold cyan]")
            with console.status("[bold green]Searching and generating answer..."):
                answer = query_rag(question)
            
            console.print(Panel(answer, title="[bold green]RAG Response[/bold green]", border_style="green"))
        elif choice == "5":
            console.print("[italic yellow]Goodbye![/italic yellow]")
            break

if __name__ == "__main__":
    main()
