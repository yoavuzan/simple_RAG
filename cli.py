from rich.console import Console

console = Console()

console.print("Hello [bold magenta]World[/bold magenta]!", ":vampire:", locals())
console.print("[underline red]This is an error[/underline red]", style="bold white on red")
from rich.table import Table

table = Table(title="סטטוס פרויקטים")

table.add_column("פרויקט", justify="right", style="cyan", no_wrap=True)
table.add_column("סטטוס", style="magenta")
table.add_column("התקדמות", justify="center")

table.add_row("Smart Campus", "בפיתוח", "75%")
table.add_row("Connect Four", "הסתיים", "100%")
table.add_row("AI Automation", "תכנון", "10%")

console.print(table)