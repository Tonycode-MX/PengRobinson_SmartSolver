#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-2.1.0}"
ARCH="${2:-$(dpkg --print-architecture 2>/dev/null || echo amd64)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DIST_APP="${ROOT_DIR}/dist/PR-SmartSolver"
PKG_NAME="pr-smartsolver"
STAGE_DIR="${ROOT_DIR}/build/deb_stage/${PKG_NAME}_${VERSION}_${ARCH}"
OUT_DEB="${ROOT_DIR}/dist/${PKG_NAME}_${VERSION}_${ARCH}.deb"

if [[ ! -d "${DIST_APP}" ]]; then
  echo "ERROR: No se encontró el directorio compilado ${DIST_APP}. Ejecuta PyInstaller primero." >&2
  exit 1
fi

rm -rf "${STAGE_DIR}"
mkdir -p \
  "${STAGE_DIR}/DEBIAN" \
  "${STAGE_DIR}/usr/lib/${PKG_NAME}" \
  "${STAGE_DIR}/usr/bin" \
  "${STAGE_DIR}/usr/share/applications" \
  "${STAGE_DIR}/usr/share/icons/hicolor/512x512/apps"

# 1. Copiar binario y librerías empaquetadas
cp -a "${DIST_APP}/." "${STAGE_DIR}/usr/lib/${PKG_NAME}/"
chmod 755 "${STAGE_DIR}/usr/lib/${PKG_NAME}/PR-SmartSolver"

# 2. Lanzador en /usr/bin/pr-smartsolver
cat > "${STAGE_DIR}/usr/bin/${PKG_NAME}" << 'EOF'
#!/usr/bin/env bash
export WEBKIT_DISABLE_DMABUF_RENDERER="${WEBKIT_DISABLE_DMABUF_RENDERER:-1}"
exec /usr/lib/pr-smartsolver/PR-SmartSolver "$@"
EOF
chmod 755 "${STAGE_DIR}/usr/bin/${PKG_NAME}"

# 3. Ícono en tema hicolor
cp "${ROOT_DIR}/assets/icon.png" "${STAGE_DIR}/usr/share/icons/hicolor/512x512/apps/${PKG_NAME}.png"
chmod 644 "${STAGE_DIR}/usr/share/icons/hicolor/512x512/apps/${PKG_NAME}.png"

# 4. Archivo .desktop para aparecer en el menú de aplicaciones y poder fijarlo al escritorio/dock
cat > "${STAGE_DIR}/usr/share/applications/${PKG_NAME}.desktop" << 'EOF'
[Desktop Entry]
Version=1.0
Type=Application
Name=PR-SmartSolver
GenericName=Peng-Robinson EOS Simulator
Comment=Simulador termodinámico multi-agente basado en la Ecuación de Estado de Peng-Robinson
Exec=/usr/bin/pr-smartsolver
Icon=pr-smartsolver
Terminal=false
Categories=Science;Education;Chemistry;Engineering;
Keywords=thermodynamics;peng-robinson;eos;chemistry;engineering;simulation;
StartupWMClass=PR-SmartSolver
EOF
chmod 644 "${STAGE_DIR}/usr/share/applications/${PKG_NAME}.desktop"

# 5. Metadatos DEBIAN/control
INSTALLED_SIZE="$(du -sk "${STAGE_DIR}/usr" | cut -f1)"
cat > "${STAGE_DIR}/DEBIAN/control" << EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: science
Priority: optional
Architecture: ${ARCH}
Maintainer: Tonycode-MX <https://github.com/Tonycode-MX/PengRobinson_SmartSolver>
Installed-Size: ${INSTALLED_SIZE}
Depends: libgtk-3-0t64 | libgtk-3-0, libwebkit2gtk-4.1-0, gir1.2-gtk-3.0, gir1.2-webkit2-4.1, python3-gi, python3-gi-cairo
Homepage: https://github.com/Tonycode-MX/PengRobinson_SmartSolver
Description: Peng-Robinson EOS Multi-Agent Desktop Simulator
 PR-SmartSolver es una aplicación de escritorio para simulación termodinámica
 de gases reales y mezclas multicomponente con la Ecuación de Estado de
 Peng-Robinson, asistida por agentes de IA (BYOK: Groq, Gemini, OpenAI, Claude)
 y gráficas interactivas Plotly.
EOF
chmod 644 "${STAGE_DIR}/DEBIAN/control"

# 6. Scripts postinst y postrm para refrescar menú de aplicaciones e íconos al instante
cat > "${STAGE_DIR}/DEBIAN/postinst" << 'EOF'
#!/usr/bin/env bash
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
EOF
chmod 755 "${STAGE_DIR}/DEBIAN/postinst"

cat > "${STAGE_DIR}/DEBIAN/postrm" << 'EOF'
#!/usr/bin/env bash
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
EOF
chmod 755 "${STAGE_DIR}/DEBIAN/postrm"

# 7. Empaquetar .deb
dpkg-deb --build --root-owner-group "${STAGE_DIR}" "${OUT_DEB}"
echo "✅ Paquete Debian 13 generado correctamente: ${OUT_DEB}"
