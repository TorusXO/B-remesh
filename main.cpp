#include "mesh.h"
#include <QtWidgets>
#include <cmath>
#include <functional>
#include <cstdio>
#include <optional>

class MeshView final : public QWidget {
public:
    const SurfaceMesh *mesh=nullptr;
    const RemeshResult *result=nullptr;
    bool sourceTopology=false;
    int markMode=0;
    std::function<void(MeshEdge,int)> markEdge;
    MeshView() { setMinimumSize(440,340); }
protected:
    void paintEvent(QPaintEvent *) override {
        QPainter p(this);
        p.fillRect(rect(),QColor("#18212a"));
        projected.clear();
        if (!mesh || mesh->vertices.empty()) return;
        p.setRenderHint(QPainter::Antialiasing);
        double minX=1e100,minY=1e100,maxX=-1e100,maxY=-1e100;
        for (auto v : mesh->vertices) {
            double x=std::cos(yaw)*v.x()-std::sin(yaw)*v.y();
            double depth=std::sin(yaw)*v.x()+std::cos(yaw)*v.y();
            double y=std::sin(pitch)*depth-std::cos(pitch)*v.z();
            projected.emplace_back(x,y);
            minX=std::min(minX,x); maxX=std::max(maxX,x);
            minY=std::min(minY,y); maxY=std::max(maxY,y);
        }
        double scale=std::min((width()-48)/std::max(1e-15,maxX-minX),(height()-48)/std::max(1e-15,maxY-minY));
        for (auto &pt : projected) pt=(pt-QPointF((minX+maxX)/2,(minY+maxY)/2))*scale+QPointF(width()/2.,height()/2.);
        drawn.clear();
        for (int id=0;id<int(mesh->faces.size());++id) {
            if (!sourceTopology && result && result->removed.count(id)) continue;
            auto &ring=(!sourceTopology && result && result->replacement.count(id)) ? result->replacement.at(id) : mesh->faces[id].corners;
            for (size_t i=0;i<ring.size();++i)
                drawn.insert(meshEdge(ring[i].vertex,ring[(i+1)%ring.size()].vertex));
        }
        auto draw=[&](const auto &edges,QColor color,qreal width){
            p.setPen(QPen(color,width));
            for (auto e : edges) p.drawLine(projected[e.first],projected[e.second]);
        };
        draw(drawn,QColor("#8193a2"),1);
        draw(mesh->boundaryEdges,QColor("#c7d3de"),1.5);
        draw(mesh->materialBorders,QColor("#ca95ff"),3.5);
        draw(mesh->guideEdges,QColor("#65e8d0"),2.5);
        draw(mesh->markedCreases,QColor("#ffb464"),1.7);
    }
    void mousePressEvent(QMouseEvent *e) override { press=last=e->position(); dragged=false; }
    void mouseMoveEvent(QMouseEvent *e) override {
        if (!(e->buttons() & Qt::LeftButton)) return;
        if ((e->position()-press).manhattanLength()>4) dragged=true;
        if (dragged) {
            QPointF d=e->position()-last;
            yaw+=d.x()*.012; pitch=std::clamp(pitch+d.y()*.012,-1.55,1.55); update();
        }
        last=e->position();
    }
    void mouseReleaseEvent(QMouseEvent *e) override {
        if (e->button()!=Qt::LeftButton || dragged || !markMode || !markEdge || !mesh) return;
        double best=8.; std::optional<MeshEdge> found;
        for (auto edge : drawn) {
            QPointF a=projected[edge.first],d=projected[edge.second]-a;
            double length2=QPointF::dotProduct(d,d);
            if (!length2) continue;
            double t=std::clamp(QPointF::dotProduct(e->position()-a,d)/length2,0.,1.);
            double distance=QLineF(e->position(),a+t*d).length();
            if (distance<best) { best=distance; found=edge; }
        }
        if (found) markEdge(*found,markMode);
    }
private:
    double yaw=.56,pitch=.48;
    QPointF press,last;
    bool dragged=false;
    std::vector<QPointF> projected;
    std::set<MeshEdge> drawn;
};

class Window : public QWidget {
    SurfaceMesh mesh;
    RemeshResult result{};
    MeshView *view=new MeshView;
    QSpinBox *target=new QSpinBox;
    QLabel *status=new QLabel;
    QPushButton *save=new QPushButton("Export OBJ…");
    QString source;
    void refresh() {
        if (source.isEmpty()) return;
        try { result=remesh(mesh,target->value()); }
        catch (const std::exception &error) {
            status->setText(error.what()); save->setEnabled(false); return;
        }
        status->setText(QString("%1 input faces  →  %2 output faces    |    %3 creases · %4 material borders · %5 guide edges")
            .arg(mesh.faces.size()).arg(result.faceCount).arg(mesh.markedCreases.size()).arg(mesh.materialBorders.size()).arg(mesh.guideEdges.size()));
        bool refined=result.refined && !view->sourceTopology;
        view->mesh=refined ? result.refined.get() : &mesh;
        view->result=refined ? nullptr : &result; view->update(); save->setEnabled(true);
    }
    void load(const QString &path) {
        if (path.isEmpty()) return;
        try {
            auto loaded=SurfaceMesh::load(path);
            mesh=std::move(loaded); source=path;
            setWindowTitle("B-remesh  /  "+QFileInfo(path).fileName());
            QSignalBlocker block(target);
            target->setRange(1,std::max(1000000,int(mesh.faces.size()))); target->setValue((mesh.faces.size()+1)/2);
            refresh();
        } catch (const std::exception &e) { QMessageBox::warning(this,"Open mesh",e.what()); }
    }
public:
    Window(const QString &bridgeInput={}, const QString &bridgeOutput={}, int bridgeTarget=1) {
        setWindowTitle("B-remesh"); resize(960,650);
        auto layout=new QVBoxLayout(this);
        auto bar=new QHBoxLayout;
        auto open=new QPushButton("Open OBJ…");
        auto mode=new QComboBox;
        mode->addItems({"Orbit","Mark crease","Mark guide edge"});
        auto topology=new QCheckBox("Show input edges");
        bar->addWidget(open); bar->addWidget(new QLabel("Face target")); bar->addWidget(target);
        bar->addWidget(mode); bar->addWidget(topology); bar->addStretch(); bar->addWidget(save);
        layout->addLayout(bar); layout->addWidget(view,1);
        layout->addWidget(new QLabel("Drag to orbit. Click an edge in a marking mode to protect it.   •   Orange: crease   •   Purple: material border   •   Teal: guide"));
        layout->addWidget(status); save->setEnabled(false);
        if (!bridgeInput.isEmpty()) {
            open->hide();
            save->setText("Send to Blender");
            save->setShortcut(QKeySequence("Ctrl+Return"));
            save->setToolTip("Send the current result to Blender (Ctrl+Enter)");
        }
        connect(open,&QPushButton::clicked,this,[this]{load(QFileDialog::getOpenFileName(this,"Open mesh",{},"Wavefront OBJ (*.obj)"));});
        connect(target,&QSpinBox::valueChanged,this,[this]{refresh();});
        connect(topology,&QCheckBox::toggled,this,[this](bool yes){view->sourceTopology=yes;refresh();});
        connect(mode,&QComboBox::currentIndexChanged,this,[=](int m){view->markMode=m;if(m)topology->setChecked(true);});
        view->markEdge=[this](MeshEdge edge,int mode){
            if (!mesh.incidentFaces.count(edge) || !view->sourceTopology) return;
            auto &edges=mode==1?mesh.markedCreases:mesh.guideEdges;
            if (!edges.insert(edge).second) return;
            mesh.lines << QString("%1 %2 %3").arg(mode==1?"# crease":"l").arg(edge.first+1).arg(edge.second+1);
            refresh();
        };
        connect(save,&QPushButton::clicked,this,[this,bridgeOutput]{
            QFileInfo info(source);
            QString path=bridgeOutput.isEmpty() ? QFileDialog::getSaveFileName(this,"Export remeshed OBJ",info.dir().filePath(info.completeBaseName()+"-quads.obj"),"Wavefront OBJ (*.obj)") : bridgeOutput;
            if (path.isEmpty()) return;
            try { saveObj(mesh,result,path); if (!bridgeOutput.isEmpty()) close(); }
            catch (const std::exception &e) { QMessageBox::warning(this,"Export mesh",e.what()); }
        });
        QString demo=QCoreApplication::applicationDirPath()+"/beveled-housing.obj";
        if (!bridgeInput.isEmpty()) {
            load(bridgeInput);
            if (!source.isEmpty()) target->setValue(bridgeTarget);
        } else if (QFileInfo::exists(demo)) load(demo);
    }
};

// Preview Blender's surface solver on its original input for every target.
class FieldWindow final : public QWidget {
    SurfaceMesh input, preview;
    MeshView *view = new MeshView;
    QSpinBox *target = new QSpinBox;
    QLabel *status = new QLabel;
    QPushButton *send = new QPushButton("Send to Blender");
    QCheckBox *showInput = new QCheckBox("Show input edges");
    QProcess process;
    QTimer debounce, cancellation;
    QStringList args;
    QString result, workingMesh, previewFile;
    int runningTarget = 0;

    void solve() {
        if (process.state()!=QProcess::NotRunning) return;
        runningTarget=target->value();
        status->setText("Solving surface…");
        QStringList command={"--background","--factory-startup","--threads","4","--python-exit-code","1",
            "--python",args[6],"--",args[7],workingMesh,QString::number(runningTarget),args[8],args[9],
            args[10],args[11],previewFile};
        process.start(args[5],command);
    }
    void display() {
        view->mesh=showInput->isChecked() || preview.faces.empty() ? &input : &preview;
        view->update();
    }
public:
    explicit FieldWindow(const QStringList &arguments) : input(SurfaceMesh::load(arguments[2])),args(arguments) {
        result=args[3];
        workingMesh=result+".preview.blend"; previewFile=result+".preview.obj";
        setWindowTitle("B-remesh  /  Surface preview");resize(960,650);
        auto layout=new QVBoxLayout(this);auto bar=new QHBoxLayout;
        target->setRange(1,1000000);target->setValue(args[4].toInt());
        target->setKeyboardTracking(false);
        bar->addWidget(new QLabel("Quad count"));bar->addWidget(target);bar->addWidget(showInput);
        bar->addStretch();bar->addWidget(send);layout->addLayout(bar);layout->addWidget(view,1);layout->addWidget(status);
        send->setEnabled(false);send->setShortcut(QKeySequence("Ctrl+Return"));
        debounce.setSingleShot(true);debounce.setInterval(180);
        connect(&debounce,&QTimer::timeout,this,[this]{ solve(); });
        connect(target,&QSpinBox::valueChanged,this,[this]{send->setEnabled(false);debounce.start();});
        connect(showInput,&QCheckBox::toggled,this,[this]{display();});
        connect(&process,&QProcess::errorOccurred,this,[this](QProcess::ProcessError error){
            if(error==QProcess::FailedToStart) status->setText(process.errorString());
        });
        connect(&process,&QProcess::finished,this,[this](int code,QProcess::ExitStatus){
            QString error=QString::fromUtf8(process.readAllStandardError()).trimmed().section('\n',-1);
            process.readAllStandardOutput();
            if(target->value()!=runningTarget){debounce.start();return;}
            if(code!=0){status->setText(error.isEmpty()?"Surface solve failed":error);return;}
            try {
                preview=SurfaceMesh::load(previewFile);display();
                status->setText(QString("%1 input faces  →  %2 output quads").arg(input.faces.size()).arg(preview.faces.size()));
                send->setEnabled(true);
            } catch(const std::exception &e){status->setText(e.what());}
        });
        connect(send,&QPushButton::clicked,this,[this]{
            if(!QFile::copy(workingMesh,result)){status->setText("Could not return the surface result");return;}
            close();
        });
        connect(&cancellation,&QTimer::timeout,this,[this]{if(QFileInfo::exists(result+".cancel")) close();});
        cancellation.start(100);display();debounce.start();
    }
    ~FieldWindow() override {
        process.disconnect(this);
        if(process.state()!=QProcess::NotRunning){process.kill();process.waitForFinished(3000);}
    }
};

static void reportBatchStage(double fraction, const QString &stage) {
    const QString path = qEnvironmentVariable("BREMESH_PROGRESS_LOG");
    if (path.isEmpty()) return;
    QFile stream(path);
    if (stream.open(QIODevice::WriteOnly | QIODevice::Append)) {
        const QJsonArray update{fraction, stage};
        stream.write(QJsonDocument(update).toJson(QJsonDocument::Compact) + '\n');
    }
}

int main(int argc,char **argv) {
    if (argc>1 && QByteArray(argv[1])=="--remesh") {
        QCoreApplication app(argc,argv);
        auto args=app.arguments();
        if (args.size()!=5) { std::fprintf(stderr,"Usage: B-remesh --remesh input.obj output.obj face_target\n");return 2; }
        try {
            bool ok;
            int target=args[4].toInt(&ok);
            if (!ok || target<1) throw std::runtime_error("Invalid face target");
            reportBatchStage(0.34, "Reading engine input");
            auto mesh=SurfaceMesh::load(args[2]);
            reportBatchStage(0.35, target > int(mesh.faces.size()) ? "Refining quad rows" : "Matching compatible faces");
            auto result=remesh(mesh,target);
            reportBatchStage(0.38, "Writing engine output");
            saveObj(mesh,result,args[3]);
            std::printf("%zu -> %d faces\n",mesh.faces.size(),result.faceCount);
            return 0;
        } catch (const std::exception &e) { std::fprintf(stderr,"%s\n",e.what());return 1; }
    }
    QApplication app(argc,argv);
    const auto args=app.arguments();
    if(args.value(1)=="--blender-field") {
        if(args.size()!=12 || QFileInfo::exists(args[3])) return 2;
        try { FieldWindow window(args);window.show();return app.exec(); }
        catch(const std::exception &e){std::fprintf(stderr,"%s\n",e.what());return 1;}
    }
    const bool bridge=args.value(1)=="--blender";
    bool valid=false;
    int target=args.value(4).toInt(&valid);
    if (bridge && (args.size()!=5 || !valid || target<1 || !QFileInfo::exists(args[2]) || QFileInfo::exists(args[3]))) return 2;
    Window window(bridge?args[2]:QString(),bridge?args[3]:QString(),target);
    window.show();
    if (app.arguments().contains("--smoke-test")) QTimer::singleShot(200,&app,&QCoreApplication::quit);
    return app.exec();
}
