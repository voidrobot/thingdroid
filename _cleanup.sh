#!/bin/bash
# Workspace cleanup and optimization script

# Ensure script is executed from the package/workspace root
WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${WORKSPACE_DIR}"

echo "=== Starting Workspace Cleanup inside: ${WORKSPACE_DIR} ==="

# 1. Clean garbage metadata and cache files in a single traversal
# Excluding build/install/log/.git/repos/.venv folders to prevent side-effects
echo "-> Cleaning cache and OS-specific metadata files..."
find . -type d \( -path "./.git" -o -path "./repos" -o -path "./.venv" -o -path "./build" -o -path "./install" -o -path "./log" \) -prune -o \
       \( -name ".DS_Store" -o -name "._*" -o -name "*.pyc" -o -name "*~" \) -type f -exec rm -f {} + -o \
       \( -name "__pycache__" \) -type d -exec rm -rf {} +

# 2. Assign execution permission (+x) safely to all source Python scripts
echo "-> Assigning execute permissions to Python source nodes..."
find . -type d \( -path "./.git" -o -path "./repos" -o -path "./.venv" -o -path "./build" -o -path "./install" -o -path "./log" \) -prune -o \
       -name "*.py" -type f -print0 | xargs -0 -r chmod +x

# 3. Create .gitkeep in empty directories to preserve structure in git
echo "-> Ensuring empty directories contain .gitkeep..."
find . -type d \( -path "./.git" -o -path "./repos" -o -path "./.venv" -o -path "./build" -o -path "./install" -o -path "./log" \) -prune -o \
       -type d -empty -exec touch {}/.gitkeep \;

# 4. Format C++ source files using clang-format if available in the system
if command -v clang-format &> /dev/null; then
    echo "-> Formatting C++ source files using clang-format..."
    find . -type d \( -path "./.git" -o -path "./repos" -o -path "./.venv" -o -path "./build" -o -path "./install" -o -path "./log" \) -prune -o \
           \( -name "*.cpp" -o -name "*.hpp" -o -name "*.h" -o -name "*.c" \) -type f -print0 | xargs -0 -r clang-format -i
else
    echo "-> [SKIP] clang-format is not installed on this system. Skipping C++ formatting."
fi

# 5. Format XML/URDF/Xacro/SRDF files using xmllint if available in the system
if command -v xmllint &> /dev/null; then
    echo "-> Formatting XML/URDF/Xacro/SRDF files using xmllint..."
    find . -type d \( -path "./.git" -o -path "./repos" -o -path "./.venv" -o -path "./build" -o -path "./install" -o -path "./log" \) -prune -o \
           \( -name "*.urdf" -o -name "*.xacro" -o -name "*.srdf" -o -name "*.xml" \) -type f -print0 | while IFS= read -r -d '' file; do
               # xmllint does not support in-place editing. Use safe temp redirection.
               tmp_file=$(mktemp)
               if xmllint --format --recover "${file}" > "${tmp_file}" 2>/dev/null; then
                   mv "${tmp_file}" "${file}"
               else
                   rm -f "${tmp_file}"
               fi
           done
else
    echo "-> [SKIP] xmllint is not installed on this system. Skipping XML formatting."
fi

echo "=== Cleanup completed successfully ==="
