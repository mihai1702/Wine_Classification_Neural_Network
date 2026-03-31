import threading

from neuron import Neuron
from layer import Layer
from network import Network
import tkinter as tk
from tkinter import ttk, filedialog
from tkinter import messagebox
from data_utils import load_csv, normalize_dataset, split_dataset, prepare_data
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# =========================
# UI HELPER CLASS
# =========================
class UI:
    def creat_window(self, title, width, height, backcolor):
        window = tk.Tk()
        window.title(title)
        window.geometry(f"{width}x{height}")
        window.configure(bg=backcolor)
        return window

    def show_message(self, text, title=None, style=None, command1=None, command2=None):
        if style is None:
            messagebox.showinfo(title, text)
        elif style == 0:
            messagebox.showinfo(title, text)
        elif style == 1:
            messagebox.showwarning(title, text)
        elif style == 2:
            messagebox.showerror(title, text)
        elif style == 3:
            result = messagebox.askokcancel(title, text)
            (command1 if result else command2)()
        elif style == 4:
            result = messagebox.askyesno(title, text)
            (command1 if result else command2)()

    def creat_button(self, window, text, x, y, width, height, bg, fg, command):
        control = tk.Button(window, text=text, bg=bg, fg=fg, command=command)
        control.place(x=x, y=y, width=width, height=height)
        return control

    def creat_entry(self, window, text, x, y, width, height, bg, fg, font_size, var):
        control = tk.Entry(window, bg=bg, fg=fg, font=(None, font_size), textvariable=var)
        control.insert(tk.END, text)
        control.place(x=x, y=y, width=width, height=height)
        return control

    def creat_label(self, window, text, x, y, width, height, bg, fg, font_size):
        control = tk.Label(window, text=text, bg=bg, fg=fg, font=(None, font_size), wraplength=width)
        control.place(x=x, y=y, width=width, height=height)
        return control

    def creat_frame(self, window, x, y, width, height, bg):
        control = tk.Frame(window, bg=bg)
        control.place(x=x, y=y, width=width, height=height)
        return control


# =========================
# MAIN USER CLASS
# =========================
class User:
    def __init__(self):
        self.hidden_layer_entries = []
        self.init_ui()

    def init_ui(self):
        self.ui = UI()
        self.mainWindow = self.ui.creat_window("Neural Network GUI", 1200, 700, '#D3D3D3')

        # FRAME
        self.frame1 = self.ui.creat_frame(self.mainWindow, 712, 416, 100, 100, '#D3D3D3')

        # LOAD CSV
        self.loadCSVButton = self.ui.creat_button(
            self.mainWindow, 'Load CSV', 20, 46, 80, 30, '#D3D3D3', '#000000', self.loadCSV_click
        )
        self.label3 = self.ui.creat_label(self.mainWindow, '', 114, 54, 400, 20, '#D3D3D3', '#000000', 10)

        self.loadModelButton = self.ui.creat_button(self.mainWindow, 'Load Model', 20, 80, 80, 30, '#D3D3D3', '#000000', self.loadModel_click)

        # INPUT/OUTPUT SETTINGS
        self.label4 = self.ui.creat_label(self.mainWindow, 'Input neurons:', 5, 117, 100, 20, '#D3D3D3', '#000000', 10)
        self.entry5_var = tk.StringVar()
        self.entry5 = self.ui.creat_entry(self.mainWindow, '', 112, 117, 100, 20, '#FFFFFF', '#000000', 10, self.entry5_var)
        self.entry5_var.trace_add('write', self.on_entry5_textchange)

        self.label6 = self.ui.creat_label(self.mainWindow, 'Output neurons:', 5, 153, 100, 20, '#D3D3D3', '#000000', 10)
        self.entry7_var = tk.StringVar()
        self.entry7 = self.ui.creat_entry(self.mainWindow, '', 113, 152, 100, 20, '#FFFFFF', '#000000', 10, self.entry7_var)
        self.entry7_var.trace_add('write', self.on_entry7_textchange)

        # HIDDEN LAYERS
        self.label8 = self.ui.creat_label(self.mainWindow, 'Hidden Layers:', 6, 186, 100, 20, '#D3D3D3', '#000000', 10)
        self.entry9_var = tk.StringVar()
        self.entry9 = self.ui.creat_entry(self.mainWindow, '', 113, 184, 100, 20, '#FFFFFF', '#000000', 10, self.entry9_var)
        self.entry9_var.trace_add('write', self.on_entry9_textchange)

        # TRAINING PARAMS
        self.label10 = self.ui.creat_label(self.mainWindow, 'Learning rate', 5, 330, 100, 20, '#D3D3D3', '#000000', 10)
        self.label11 = self.ui.creat_label(self.mainWindow, 'Epochs', 5, 360, 100, 20, '#D3D3D3', '#000000', 10)
        self.label12 = self.ui.creat_label(self.mainWindow, 'Error threshold', 5, 390, 100, 20, '#D3D3D3', '#000000', 10)

        self.entry15_var = tk.StringVar()
        self.entry15 = self.ui.creat_entry(self.mainWindow, '', 113, 330, 100, 20, '#FFFFFF', '#000000', 10, self.entry15_var)
        self.entry15_var.trace_add('write', self.on_entry15_textchange)

        self.entry17_var = tk.StringVar()
        self.entry17 = self.ui.creat_entry(self.mainWindow, '', 112, 360, 100, 20, '#FFFFFF', '#000000', 10, self.entry17_var)
        self.entry17_var.trace_add('write', self.on_entry17_textchange)

        self.entry18_var = tk.StringVar()
        self.entry18 = self.ui.creat_entry(self.mainWindow, '', 112, 390, 100, 20, '#FFFFFF', '#000000', 10, self.entry18_var)
        self.entry18_var.trace_add('write', self.on_entry18_textchange)

        self.train_button = self.ui.creat_button(self.mainWindow, 'Train Network', 2, 450, 100, 30, '#D3D3D3', '#000000', self.train_network_button)
        self.test_button = self.ui.creat_button(self.mainWindow, 'Test Network', 116, 450, 100, 30, '#D3D3D3', '#000000', self.test_network_button)

        self.progress = ttk.Progressbar(self.mainWindow, orient="horizontal", length=200, mode="determinate")
        self.progress.place(x=2, y=488, width=215, height=5)

        self.button22 = self.ui.creat_button(self.mainWindow, 'Show results', 2, 500, 100, 30, '#D3D3D3', '#000000', self.button22_click)
        self.button23 = self.ui.creat_button(self.mainWindow, 'Save Model', 116, 500, 100, 30, '#D3D3D3', '#000000', self.button23_click)


        # MAT PLOT LIB GRAPH
        self.figure=Figure(figsize=(5, 4), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title("Training error")
        self.ax.set_xlabel("Epochs")
        self.ax.set_ylabel("Error")

        self.canvas_plot = FigureCanvasTkAgg(self.figure, master=self.mainWindow)
        self.canvas_plot_widget = self.canvas_plot.get_tk_widget()
        self.canvas_plot_widget.place(x=300, y=100, width=800, height=500)


    # =========================
    # LOGIC & CALLBACKS
    # =========================
    def loadCSV_click(self):
        path, data = load_csv()
        if not path:
            return

        self.csv_path = path

        self.show_data_window(data)

    def on_entry5_textchange(self, *args):
        print(f"Entry5 text: {self.entry5_var.get()}")

    def on_entry7_textchange(self, *args):
        print(f"Entry7 text: {self.entry7_var.get()}")

    def on_entry9_textchange(self, *args):
        self.on_hidden_layers_change(self, *args)

    def on_entry15_textchange(self, *args):
        print(f"Learning rate: {self.entry15_var.get()}")

    def button16_click(self):
        self.ui.show_message('button16 Clicked!')

    def on_entry17_textchange(self, *args):
        print(f"Epochs: {self.entry17_var.get()}")

    def on_entry18_textchange(self, *args):
        print(f"Error threshold: {self.entry18_var.get()}")

    def train_network_button(self):
        try:
            input_neurons = int(self.entry5_var.get())
            output_neurons = int(self.entry7_var.get())
            hidden_layers = [int(entry.get()) for _, entry in self.hidden_layer_entries]
            learning_rate = float(self.entry15_var.get())
            epochs = int(self.entry17_var.get())
            error_threshold = float(self.entry18_var.get())

            if not hasattr(self, "train_data") or self.train_data is None:
                messagebox.showerror("Error", "Please load a CSV file")
                return

            layers =[]

            prev_neurons = input_neurons
            for h in hidden_layers:
                neurons = [Neuron(prev_neurons, "Sum","Sigmoid", 0, 1, 1, learning_rate) for _ in range(h)]
                layer = Layer(neurons)
                layers.append(layer)
                prev_neurons = h

            neurons_out = [Neuron(prev_neurons, "Sum","Sigmoid", 0, 1, 1, learning_rate) for _ in range(output_neurons)]
            output_layer = Layer(neurons_out)
            layers.append(output_layer)

            self.network = Network(layers)

            threading.Thread(target=self.run_training, args=(epochs, error_threshold)).start()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start training: {e}")


    def test_network_button(self):
        try:
            if not hasattr(self, "network") or self.network is None:
                messagebox.showerror("Error", "Please train the model first")
                return
            if not hasattr(self, "test_data") or not self.test_data:
                messagebox.showerror("Error", "No test data found! Please load a CSV first.")
                return

            total_loss = 0
            predictions = []

            for inputs, targets in self.test_data:
                outputs = self.network.predict(inputs)
                loss = self.network.compute_loss(outputs, targets)
                total_loss += loss
                predictions.append((targets[0], outputs[0]))

            avg_loss = total_loss / len(self.test_data)

            correct = sum(1 for t, o in predictions if abs(t-o) <0.5)
            accuracy = (correct / len(self.test_data))*100
            self.predictions = predictions
            messagebox.showinfo("Test result", f"Average loss (MSE): {avg_loss:.5f}\n Approx. Accuracy: {accuracy:.2f}%")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start testing: {e}")


    def button22_click(self):
        self.show_test_results(self.predictions)

    def button23_click(self):
        if not hasattr(self, "network") or self.network is None:
            messagebox.showerror("Error", "No trained model to save!")
            return

        filepath = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if not filepath:
            return

        try:
            self.network.save_model(filepath)
            messagebox.showinfo("Success", f"Model saved successfully!\nPath: {filepath}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save model: {e}")

    def loadModel_click(self):
        filepath = filedialog.askopenfilename(
            title="Load Model",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )

        if not filepath:
            return

        try:
            self.network = Network.load_model(filepath)
            messagebox.showinfo("Success", f"Model loaded successfully!\nPath: {filepath}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")


    def show_data_window(self, raw_data):
        win = tk.Toplevel(self.mainWindow)
        win.title("Dataset Preview")
        win.geometry("1200x600")
        win.configure(bg="#ECECEC")

        train_data_raw, test_data_raw = split_dataset(raw_data, 0.8)
        self.label3.configure(text=f"Loaded: {self.csv_path.split('/')[-1]} | {len(train_data_raw)} train rows | {len(test_data_raw)} test rows")

        self.train_data_raw = train_data_raw
        self.test_data_raw = test_data_raw

        tk.Label(win, text="Training Data", bg="#ECECEC", font=("Segoe UI", 11, "bold")).pack(pady=5)

        train_frame = tk.Frame(win)
        train_frame.pack(pady=5, fill="both", expand=True)

        train_tree = ttk.Treeview(train_frame, show="headings")
        cols = [
        "Fixed acidity", "Volatile acidity", "Citric acid", "Residual sugar",
        "Chlorides", "Free sulfur dioxide", "Total sulfur dioxide", "Density",
        "pH", "Sulphates", "Alcohol", "Quality"
    ]
        train_tree["columns"] = cols
        for c in cols:
            train_tree.heading(c, text=c)
            train_tree.column(c, width=80, anchor="center")

        for row in train_data_raw[:50]:
            train_tree.insert("", "end", values=row)
        train_tree.pack(fill="both", expand=True)

        # === TEST TABLE ===
        tk.Label(win, text="Testing Data", bg="#ECECEC", font=("Segoe UI", 11, "bold")).pack(pady=5)
        test_frame = tk.Frame(win)
        test_frame.pack(pady=5, fill="both", expand=True)

        test_tree = ttk.Treeview(test_frame, show="headings")
        test_tree["columns"] = cols
        for c in cols:
            test_tree.heading(c, text=c)
            test_tree.column(c, width=80, anchor="center")

        for row in test_data_raw[:50]:
            test_tree.insert("", "end", values=row)
        test_tree.pack(fill="both", expand=True)

        # === BUTTONS ===
        def normalize_action():
            normalized_data, self.minmax = normalize_dataset(raw_data)
            train_data_raw, test_data_raw = split_dataset(normalized_data, 0.8)
            self.train_data = prepare_data(train_data_raw)
            self.test_data = prepare_data(test_data_raw)

            # Clear tables
            for t in train_tree.get_children():
                train_tree.delete(t)
            for t in test_tree.get_children():
                test_tree.delete(t)

            # Repopulate normalized data
            for row in train_data_raw[:50]:
                train_tree.insert("", "end", values=row)
            for row in test_data_raw[:50]:
                test_tree.insert("", "end", values=row)

            messagebox.showinfo("Success", "Data normalized successfully!")

        btn_frame = tk.Frame(win, bg="#ECECEC")
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Normalize Data", command=normalize_action, bg="#D3D3D3").pack(side="left", padx=5)
        tk.Button(btn_frame, text="Close", command=win.destroy, bg="#D3D3D3").pack(side="left", padx=5)


    def clear_hidden_layers(self):
        for lbl, entry in self.hidden_layer_entries:
            lbl.destroy()
            entry.destroy()
        self.hidden_layer_entries.clear()

    def on_hidden_layers_change(self, *args):
        self.clear_hidden_layers()
        try:
            count = int(self.entry9_var.get())
        except ValueError:
            return

        start_y= 235
        for i in range(count):
            lbl = tk.Label(self.mainWindow, text=f'Hidden layer {i + 1} neurons:', bg='#D3D3D3')
            lbl.place(x=19, y=start_y+i*30, width=150, height=20)
            var = tk.StringVar()
            entry = tk.Entry(self.mainWindow, textvariable=var)
            entry.place(x=185, y=start_y+i*30, width=50, height=20)
            self.hidden_layer_entries.append((lbl, entry))

    def update_error_plot(self, errors):
        self.ax.clear()
        self.ax.set_title("Training Error")
        self.ax.set_xlabel("Epoch")
        self.ax.set_ylabel("Error")

        self.ax.plot(range(1, len(errors) + 1), errors, marker='o', color='b')
        self.canvas_plot.draw()

    def run_training(self, epochs, error_threshold):
        self.progress['maximum'] = epochs
        self.progress['value'] = 0
        self.progress.update()

        errors = []

        for epoch in range(epochs):
            total_loss = 0

            for inputs, targets in self.train_data:
                outputs = self.network.forward(inputs)
                self.network.backward(targets)
                self.network.update_weights()
                total_loss += self.network.compute_loss(outputs, targets)

            avg_loss = total_loss / len(self.train_data)
            errors.append(avg_loss)

            self.progress['value'] = epoch + 1
            self.update_error_plot(errors)
            self.progress.update_idletasks()

            if avg_loss < error_threshold:
                break

        messagebox.showinfo("Training Complete", f"Final Loss: {errors[-1]:.5f}")

    def show_test_results(self, predictions):
        if not predictions:
            return

        real_vals = [t for t, _ in predictions]
        predicted_vals = [o for _, o in predictions]

        fig = Figure(figsize=(5, 4), dpi=100)
        ax = fig.add_subplot(111)
        ax.plot(real_vals, label="Real", color='green')
        ax.plot(predicted_vals, label="Predicted", color='red')
        ax.set_title("Test Results")
        ax.set_xlabel("Sample")
        ax.set_ylabel("Output Value")
        ax.legend()

        win = tk.Toplevel(self.mainWindow)
        win.title("Test Results Graph")

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    user = User()
    user.mainWindow.mainloop()
