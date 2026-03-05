# Austria Temperature Map

This is an interactive map displaying the maximum and minimum temperatures across Austria from 2015-2024.

## How to Run Locally

To run this map on your local machine, you need to use a local web server. This is because the map loads data files (`.json`) and modern browsers restrict this for security reasons when you open the `leaflet_map.html` file directly from your filesystem.

Using a simple local server resolves this. The easiest way is to use Python's built-in server.

### Prerequisites

-   Python 3 installed on your system.
    -   macOS usually comes with Python pre-installed. You can check by opening Terminal and typing `python3 --version`.
    -   On Windows, you can download it from [python.org](https://www.python.org/downloads/). Make sure to check the box that says "Add Python to PATH" during installation.

### Instructions

1.  **Open your terminal:**
    *   **On macOS:** Open the `Terminal` app.
    *   **On Windows:** Open `Command Prompt` or `PowerShell`.

2.  **Navigate to the project directory:**
    Use the `cd` (change directory) command. For example, if the project is on your desktop, you would type:
    ```bash
    cd Desktop/austria-temperature-map
    ```
    (Replace with the actual path to the project folder).

3.  **Start the local web server:**
    *   **On macOS:**
        ```bash
        python3 -m http.server
        ```
    *   **On Windows:**
        ```bash
        py -m http.server
        ```
        If that doesn't work, try:
        ```bash
        python -m http.server
        ```

4.  **View the map:**
    After running the command, you will see a message like `Serving HTTP on 0.0.0.0 port 8000 (http://0.0.0.0:8000/) ...`.
    Open your web browser and go to the following address:
    [http://localhost:8000/leaflet_map.html](http://localhost:8000/leaflet_map.html)

    The map should now load correctly.

5.  **To stop the server:**
    Go back to your terminal window and press `Ctrl + C`.
