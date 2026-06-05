import engine
import os
import sys

# Set working directory to the folder containing main.py
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def main():
    print("Engine Console Ready")
    print("Type 'help' for commands. Type 'exit' to quit.\n")

    while True:
        cmd = input("engine> ").strip()

        if cmd == "exit":
            break

        if cmd == "help":
            print("""
Commands:
  annotate organize
  annotate run
  augment
  train
  preview
  process <size> <model_path> <folder_path>
""")
            continue

        # ---------- Annotate ----------
        if cmd == "annotate organize":
            engine.annotate.organize()
            continue

        if cmd == "annotate run":
            engine.annotate.run()
            continue

        # ---------- Augment ----------
        if cmd == "augment":
            engine.augment.run()
            continue

        # ---------- Train ----------
        if cmd == "train":
            engine.train.run()
            continue

        # ---------- Preview ----------
        if cmd.startswith("preview"):
            # parts = cmd.split()
            # if len(parts) != 4:
            #     print("Usage: preview <size> <model_path> <image_path>")
            #     continue
            # size = int(parts[1])
            # model = parts[2]
            # image = parts[3]
            engine.preview.run_img()
            continue

        # ---------- Batch Process ----------
        if cmd.startswith("process"):
            parts = cmd.split()
            if len(parts) != 4:
                print("Usage: process <size> <model_path> <folder_path>")
                continue
            size = int(parts[1])
            model = parts[2]
            folder = parts[3]
            engine.process.process_folder(size, model, folder)
            continue

        print("Unknown command. Type 'help'.")

if __name__ == "__main__":
    main()
