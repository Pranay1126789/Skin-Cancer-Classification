import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             cohen_kappa_score, matthews_corrcoef, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    cohen_kappa_score, matthews_corrcoef, confusion_matrix)
import seaborn as sns
from matplotlib.font_manager import FontProperties
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import roc_auc_score,auc
from sklearn.metrics import roc_curve
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
from tabulate import tabulate
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from sklearn.metrics import precision_recall_curve, average_precision_score
import os
from matplotlib.lines import Line2D

        



'''==========================================================================
                          Performance Metrics
==========================================================================='''
def Metrics(prd_data):
    y_true = prd_data[:, 0].astype(int)

    models = {
        "Proposed": prd_data[:, 1].astype(int),
        "DGSNLA": prd_data[:, 2].astype(int),
        "EViT_Dens169": prd_data[:, 3].astype(int),
        "ID_ResNetV2": prd_data[:, 4].astype(int),
        "ResNet_LSTM": prd_data[:, 5].astype(int),
        "DL_PCMNet": prd_data[:, 6].astype(int)}


    classes = np.unique(y_true)
    n_classes = len(classes)

    def compute_specificity(y_true, y_pred, n_classes):
        cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
        specificity_list = []
        sensitivity_list = []

        for i in range(n_classes):
            tp = cm[i, i]
            fn = cm[i, :].sum() - tp
            fp = cm[:, i].sum() - tp
            tn = cm.sum() - (tp + fp + fn)

            specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
            sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0

            specificity_list.append(specificity)
            sensitivity_list.append(sensitivity)

        avg_spec = np.mean(specificity_list)
        avg_sens = np.mean(sensitivity_list)
        return avg_spec, avg_sens, cm

    all_metrics = {}

    for name, y_pred in models.items():
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        spec, sens, cm = compute_specificity(y_true, y_pred, n_classes)
       
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-8, None))) * 100
        r2 = r2_score(y_true, y_pred)
        pcc = np.corrcoef(y_true, y_pred)[0, 1] if len(np.unique(y_pred)) > 1 else np.nan
        mcc = matthews_corrcoef(y_true, y_pred)

        try:
            y_true_bin = label_binarize(y_true, classes=range(n_classes))
            y_pred_bin = label_binarize(y_pred, classes=range(n_classes))
            auc = roc_auc_score(y_true_bin, y_pred_bin, average='macro', multi_class='ovr')
        except:
            auc = np.nan

        all_metrics[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": recall,
            "F1-score": f1,
            "Specificity": spec,
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "AUC": auc,
            "Confusion_Matrix": cm } 


    return all_metrics



def plot(y_test,prd_pro,prd_DGSNLA,prd_EVit_Dens,prd_ID_resnet,prd_resnet_lstm,prd_dl_pcmnet):
    
        prd_data= [y_test,prd_pro,prd_DGSNLA,prd_EVit_Dens,prd_ID_resnet,prd_resnet_lstm,prd_dl_pcmnet]
        
        # np.save('features/prd_data.npy',prd_data)
        prd_data = np.load('features/prd_data.npy',allow_pickle=True)
        
      
        metrics_data = Metrics(prd_data)
        
        # np.save('features/metrics_data.npy',metrics_data)                
        metrics_data = np.load("features/metrics_data.npy", allow_pickle=True).item()

        models = ["Proposed", "DGSNLA", "EViT_Dens169", "ID_ResNetV2", "ResNet_LSTM", "DL_PCMNet"]
        headers = ['Accuracy', 'Precision', 'Recall', 'F1-score','Specificity','MSE','RMSE','MAE']
        table_data = []

        for model in models:
            raw_metrics = metrics_data[model]
            keys = ['Accuracy', 'Precision', 'Recall', 'F1-score','Specificity','MSE','RMSE','MAE']
            formatted_metrics = [
                f"{raw_metrics[k]*100:.2f}" if k != 'MAE' else f"{raw_metrics[k]:.3f}"
                for k in keys]
            table_data.append([model] + formatted_metrics)
        
        print("\nMetrics for Each Model:\n")
        print(tabulate(table_data, headers=headers, tablefmt='fancy_grid', stralign='center', numalign='center'))
        
     
        
        def get_num_classes(y_true, prd_data):
            all_labels = list(y_true)
        
            for i in range(1, prd_data.shape[1]):
                try:
                    all_labels.extend(list(np.array(prd_data[:, i]).astype(int)))
                except:
                    pass
        
            return int(np.max(all_labels)) + 1
        
        
   
        def labels_to_onehot(y, n_classes):
            y = np.clip(y.astype(int), 0, n_classes - 1)
        
            onehot = np.zeros((len(y), n_classes))
            onehot[np.arange(len(y)), y] = 1
            return onehot
        
        
        
        def AUC_curve(y_true, y_pred_prob, n_classes):
        
            y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
        
            fpr, tpr, _ = roc_curve(
                y_true_bin.ravel(),
                y_pred_prob.ravel()
            )
        
            auc_score = roc_auc_score(
                y_true_bin,
                y_pred_prob,
                average="micro"
            )
        
            return fpr, tpr, auc_score
        
        

        def plot_roc_curve(prd_path):
        
            font_label = FontProperties(
                family='Times New Roman',
                weight='bold',
                size=18
            )
        
            font_legend = FontProperties(
                family='Times New Roman',
                weight='bold',
                size=14
            )
        
            prd_data = np.load(prd_path, allow_pickle=True)
            y_true = prd_data[:, 0].astype(int)
            n_classes = get_num_classes(y_true, prd_data)
        
            models = {
                "Proposed": prd_data[:, 1],
                "DGSNLA": prd_data[:, 2],
                "EViT_Dens169": prd_data[:, 3],
                "ID_ResNetV2": prd_data[:, 4],
                "ResNet_LSTM": prd_data[:, 5],
                "DL_PCMNet": prd_data[:, 6]
            }
        
            plt.figure()
            plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
        
            colors = ['#334fff', '#761b4e', '#ff3346',
                      '#8ad106', '#5006d1', '#ff8800']
        
            for i, (name, y_pred) in enumerate(models.items()):
        
                y_pred = np.array(y_pred)
  
                if len(y_pred.shape) == 2:
                    y_pred_prob = y_pred
                else:
                    y_pred_prob = labels_to_onehot(y_pred, n_classes)

                min_len = min(len(y_true), len(y_pred_prob))
                y_true_fixed = y_true[:min_len]
                y_pred_prob_fixed = y_pred_prob[:min_len]
                fpr, tpr, auc_score = AUC_curve(
                    y_true_fixed,
                    y_pred_prob_fixed,
                    n_classes
                )
        
                plt.plot(
                    fpr,
                    tpr,
                    color=colors[i],
                    linewidth=2,
                    label=f"{name} (AUC = {auc_score:.3f})"
                )
        
            plt.xlabel('False Positive Rate',
                       fontproperties=font_label)
        
            plt.ylabel('True Positive Rate',
                        fontproperties=font_label)
        
            plt.xticks(fontproperties=font_label)
            plt.yticks(fontproperties=font_label)

            plt.legend(
                prop=font_legend,
                loc="lower right")
        
            plt.tight_layout()
            plt.savefig("Graph/Roc_curve.jpg", dpi=600)
            plt.show()
        
        
        plot_roc_curve("features/prd_data.npy")


        '''====================================================================
                    Plot Confusion Matrix for Proposed Classification Model 
        ========================================================================='''
   
        
        def plot_confusion_matrix(confusion_matrix, class_names, model_name="Proposed", save_dir="Graph"):
            plt.rcParams["font.family"] = "Times New Roman"
        
            confusion_matrix = np.array(confusion_matrix)
            os.makedirs(save_dir, exist_ok=True)
        
            n_classes = len(class_names)
            numeric_labels = [str(i + 1) for i in range(n_classes)]
            plt.figure(figsize=(16, 10))
            sns.heatmap(
                confusion_matrix,
                annot=True,
                fmt="d",
                cmap="Greens",
                xticklabels=numeric_labels,
                yticklabels=numeric_labels,
                cbar=False,
                annot_kws={"size": 10, "weight": "bold", "fontname": "Times New Roman"})
        
            plt.xlabel("Predicted Label", fontsize=18, fontweight="bold")
            plt.ylabel("True Label", fontsize=18, fontweight="bold")
        
            plt.xticks(fontsize=14, fontweight="bold")
            plt.yticks(fontsize=14, fontweight="bold")
        
            plt.subplots_adjust(right=0.72)
    
            legend_labels = [f"{i+1}. {name}" for i, name in enumerate(class_names)]
        
            legend = plt.legend(
                handles=[Line2D([], [], linestyle="None") for _ in legend_labels],
                labels=legend_labels,
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                frameon=False,      
                fontsize=14,
                handlelength=0,   
                handletextpad=0.5)
    
            for text in legend.get_texts():
                text.set_fontweight("bold")
                text.set_fontname("Times New Roman")
        
            legend.get_title().set_fontweight("bold")
            legend.get_title().set_fontname("Times New Roman")
        
            plt.title(
                f"Confusion Matrix - {model_name}",
                fontsize=18,
                fontweight="bold")
        
            save_path = os.path.join(save_dir, f"Confusion_Matrix_{model_name}.jpg")
            plt.savefig(save_path, dpi=600)
        
            plt.show()
        
        class_names = [
    'basal cell carcinoma', 'blue nevus', 'clark nevus',
    'combined nevus', 'congenital nevus', 'dermal nevus',
    'dermatofibroma', 'lentigo', 'melanoma',
    'melanoma (0.76 to 1.5 mm)', 'melanoma (in situ)',
    'melanoma (less than 0.76 mm)', 'melanoma (more than 1.5 mm)',
    'melanoma metastasis', 'melanosis', 'miscellaneous',
    'recurrent nevus', 'reed or spitz nevus',
    'seborrheic keratosis', 'vascular lesion']
            
        Confusion_matrix = metrics_data["Proposed"]["Confusion_Matrix"]
    
        plot_confusion_matrix(
        Confusion_matrix,
        class_names,
        model_name="Proposed")
                
   
        def Radial_bar_chart(names, values, Range, min_value_full_ring, max_value_full_ring, Title_name, Output_path):
            lith_data = [[name, value] for name, value in zip(names, values)]
            df = pd.DataFrame(lith_data, columns=['LITH', 'PERCENTAGE'])
            num_colors = len(df)
            unique_colors = cm.tab10(np.linspace(0, 1, num_colors)) 
            data_len = len(df)
            base_colors = [
                [0.29, 0.58, 0.26],
                [0.49, 0.18, 0.56],
                [0.93, 0.69, 0.13],
                [0.85, 0.33, 0.10],
                [0.17, 0.63, 0.63]
            ]            
            if data_len > len(base_colors):
                extra_colors = cm.tab10(np.linspace(0, 1, data_len - len(base_colors)))
                extra_colors_hex = ['#%02x%02x%02x' % (int(r*255), int(g*255), int(b*255)) for r, g, b, _ in extra_colors]
                unique_colors = base_colors + extra_colors_hex
            else:
                unique_colors = base_colors[:data_len]
            fig = plt.figure(figsize=(6, 7))
            rect = [0.1, 0.1, 0.8, 0.8]
            ax_cart = fig.add_axes(rect)
            ax_cart.spines[['right', 'top', 'left', 'bottom']].set_visible(False)
            ax_cart.tick_params(axis='both', left=False, bottom=False,
                                labelbottom=False, labelleft=False)
            ax_polar_bg = fig.add_axes(rect, polar=True, frameon=False)
            ax_polar_bg.set_theta_zero_location('N')
            ax_polar_bg.set_theta_direction(1)
            for i in range(data_len):
                ax_polar_bg.barh(i, max_value_full_ring * 1.5 * np.pi / max_value_full_ring,
                                 color='grey',
                                 alpha=0.1)
            ax_polar_bg.axis('off')
            ax_polar = fig.add_axes(rect, polar=True, frameon=False)
            ax_polar.set_theta_zero_location('N')
            ax_polar.set_theta_direction(1)
            ax_polar.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2])
            ax_polar.set_xticklabels(Range,
                                     fontdict={'fontsize': 16, 'fontweight': 'bold',
                                               'color': 'black', 'family': 'Times New Roman'})
            ax_polar.set_rgrids([min_value_full_ring, max_value_full_ring/4, max_value_full_ring/2,
                                 3*max_value_full_ring/4, max_value_full_ring],
                                labels=['', '', '', '', ''],
                                angle=0,
                                fontsize=14, fontweight='bold',
                                color='black', verticalalignment='center')
            ax_polar.tick_params(axis='x', colors='black', size=16, width=1, direction='out', pad=2)
            ax_polar.tick_params(axis='y', colors='black', size=16, width=1, direction='out', pad=2)
            for i in range(data_len):
                normalized_value = (df['PERCENTAGE'][i] - min_value_full_ring) * 1.5 * np.pi / (max_value_full_ring - min_value_full_ring)
                ax_polar.barh(i, normalized_value, color=unique_colors[i])
                text_offset = normalized_value + 0.005
                ax_polar.text(normalized_value - text_offset, i, f"{df['PERCENTAGE'][i]:.2f}%",
                              color='black', fontsize=14, fontweight='bold',
                              verticalalignment='center')
            ax_polar.grid(True, color='grey', linestyle='--', linewidth=0.2, alpha=0.3)
            handles = [plt.Line2D([0], [0], color=unique_colors[i], lw=4) for i in range(data_len)]
            ax_polar.legend(handles, df['LITH'], loc='upper right', bbox_to_anchor=(1.13, 1.2),
                            prop={'family': 'Times New Roman', 'weight': 'bold', 'size': 14})
            plt.title(Title_name, fontsize=20, fontweight='bold', family='Times New Roman', y=1.13)
            plt.savefig(Output_path, dpi=600)
            plt.show()  
           
        
            
        accuracy_values = [
          metrics_data['DL_PCMNet']['Accuracy'],
          metrics_data['ResNet_LSTM']['Accuracy'],
          metrics_data['ID_ResNetV2']['Accuracy'],
          metrics_data['EViT_Dens169']['Accuracy'],
          metrics_data['DGSNLA']['Accuracy'],
          metrics_data['Proposed']['Accuracy']]
      
          
                
        accuracy_values_percentage = [value * 100 for value in accuracy_values]
        names_display =  ["DL_PCMNet", "ResNet_LSTM", "ID_ResNetV2", "EViT_Dens169", "DGSNLA", "Proposed"]
        Range_values = ['70', '80', '90', '100']
        Radial_bar_chart(names_display,
                         accuracy_values_percentage, 
                         Range_values, 70, 100, 
                         'Accuracy (%)', 
                         'Graph/Accuracy.jpg')
            
              
              
        precision_values = [
          metrics_data['DL_PCMNet']['Precision'],
          metrics_data['ResNet_LSTM']['Precision'],
          metrics_data['ID_ResNetV2']['Precision'],
          metrics_data['EViT_Dens169']['Precision'],
          metrics_data['DGSNLA']['Precision'],
          metrics_data['Proposed']['Precision']]
      
      
            
        precision_values_percentage = [value * 100 for value in precision_values]
        names_display =  ["DL_PCMNet", "ResNet_LSTM", "ID_ResNetV2", "EViT_Dens169", "DGSNLA", "Proposed"]
        Range_values = ['70', '80', '90', '100']
        Radial_bar_chart(names_display,
                         precision_values_percentage, 
                         Range_values, 70, 100, 
                         'Precision (%)', 
                         'Graph/Precision.jpg')
            
            
        
        recall_values = [
          metrics_data['DL_PCMNet']['Recall'],
          metrics_data['ResNet_LSTM']['Recall'],
          metrics_data['ID_ResNetV2']['Recall'],
          metrics_data['EViT_Dens169']['Recall'],
          metrics_data['DGSNLA']['Recall'],
          metrics_data['Proposed']['Recall']]
      
      
            
        recall_values_percentage = [value * 100 for value in recall_values]
        names_display =  ["DL_PCMNet", "ResNet_LSTM", "ID_ResNetV2", "EViT_Dens169", "DGSNLA", "Proposed"]
        Range_values = ['70', '80', '90', '100']
        Radial_bar_chart(names_display,
                         recall_values_percentage, 
                         Range_values, 70, 100, 
                         'Recall (%)', 
                         'Graph/Recall.jpg')
            
       
       
        f1score_values = [
          metrics_data['DL_PCMNet']['F1-score'],
          metrics_data['ResNet_LSTM']['F1-score'],
          metrics_data['ID_ResNetV2']['F1-score'],
          metrics_data['EViT_Dens169']['F1-score'],
          metrics_data['DGSNLA']['F1-score'],
          metrics_data['Proposed']['F1-score']]
       
       
            
        f1score_values_percentage = [value * 100 for value in f1score_values]
        names_display =  ["DL_PCMNet", "ResNet_LSTM", "ID_ResNetV2", "EViT_Dens169", "DGSNLA", "Proposed"]
        Range_values = ['70', '80', '90', '100']
        Radial_bar_chart(names_display,
                         f1score_values_percentage, 
                         Range_values, 70, 100, 
                         'F1-score (%)', 
                         'Graph/F1-score.jpg')
            
      
        Specificity_values = [
          metrics_data['DL_PCMNet']['Specificity'],
          metrics_data['ResNet_LSTM']['Specificity'],
          metrics_data['ID_ResNetV2']['Specificity'],
          metrics_data['EViT_Dens169']['Specificity'],
          metrics_data['DGSNLA']['Specificity'],
          metrics_data['Proposed']['Specificity']]
       
       
            
        Specificity_values_percentage = [value * 100 for value in Specificity_values]
        names_display =  ["DL_PCMNet", "ResNet_LSTM", "ID_ResNetV2", "EViT_Dens169", "DGSNLA", "Proposed"]
        Range_values = ['70', '80', '90', '100']
        Radial_bar_chart(names_display,
                         Specificity_values_percentage, 
                         Range_values, 70, 100, 
                         'Specificity (%)', 
                         'Graph/Specificity.jpg')
            
   
        
        
        def plot_line_graph(metric_values, model_names, Title, ylabel, save_path):
        
            assert len(metric_values) == len(model_names), \
                "metric_values and model_names must have the same length"
        
            # Global font
            plt.rcParams['font.family'] = 'Times New Roman'
            plt.rcParams['font.size'] = 14
        
            plt.figure(figsize=(8, 5))
        
            # Line plot
            plt.plot(range(len(model_names)), metric_values,
                     marker='o', linestyle='-',
                     linewidth=2, markersize=8)
        
            # Annotate values
            for i, value in enumerate(metric_values):
                plt.text(i, value + (max(metric_values)*0.01),
                         f'{value:.4f}',
                         ha='center', va='bottom',
                         fontsize=12, fontweight='bold')
        
            # Dynamic Y-limits
            min_val, max_val = min(metric_values), max(metric_values)
            padding = (max_val - min_val) * 0.2 if max_val != min_val else 0.01
            plt.ylim(max(0, min_val - padding), max_val + padding)
        
            # Labels
            plt.title(Title, fontsize=18, fontweight='bold', pad=15)
            plt.ylabel(ylabel, fontsize=16, fontweight='bold')
        
            plt.xticks(range(len(model_names)), model_names,
                       fontsize=12, fontweight='bold', rotation=0)
            plt.yticks(fontsize=12, fontweight='bold')
        
            plt.grid(True, linestyle='--', alpha=0.6)
        
            # Save
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.tight_layout()
            plt.savefig(save_path, dpi=600)
            plt.show()
        
        model_names = [
            "DL_PCMNet",
            "ResNet_LSTM",
            "ID_ResNetV2",
            "EViT_Dens169",
            "DGSNLA",
            "Proposed"
        ]
    
        mae_values = [
            metrics_data['DL_PCMNet']['MAE'],
            metrics_data['ResNet_LSTM']['MAE'],
            metrics_data['ID_ResNetV2']['MAE'],
            metrics_data['EViT_Dens169']['MAE'],
            metrics_data['DGSNLA']['MAE'],
            metrics_data['Proposed']['MAE']
        ]
        
        plot_line_graph(
            mae_values,
            model_names,
            Title="Mean Absolute Error (MAE)",
            ylabel="MAE",
            save_path="Graph/MAE.jpg"
        )
        
        mse_values = [
            metrics_data['DL_PCMNet']['MSE'],
            metrics_data['ResNet_LSTM']['MSE'],
            metrics_data['ID_ResNetV2']['MSE'],
            metrics_data['EViT_Dens169']['MSE'],
            metrics_data['DGSNLA']['MSE'],
            metrics_data['Proposed']['MSE']
        ]
        
        plot_line_graph(
            mse_values,
            model_names,
            Title="Mean Square Error (MSE)",
            ylabel="MSE",
            save_path="Graph/MSE.jpg"
        )
        
        rmse_values = [
            metrics_data['DL_PCMNet']['RMSE'],
            metrics_data['ResNet_LSTM']['RMSE'],
            metrics_data['ID_ResNetV2']['RMSE'],
            metrics_data['EViT_Dens169']['RMSE'],
            metrics_data['DGSNLA']['RMSE'],
            metrics_data['Proposed']['RMSE']
        ]
        
        plot_line_graph(
            rmse_values,
            model_names,
            Title="Root Mean Square Error (RMSE)",
            ylabel="RMSE",
            save_path="Graph/RMSE.jpg"
        )
            
 
'''==================================================================================
    Function to plot and save the graph of Training and Testing of accuracy and loss
  ==================================================================================='''


'===== accuracy ====='

colors = ['#85079E', '#D57100']
# colors = ['#E32D42', '#255E25']

def plot_and_save(train_file_path, test_file_path, train_ylabel, test_ylabel, output_filename, colors):
    train_data = pd.read_pickle('features/train_accuracy.pkl')
    test_data = pd.read_pickle(test_file_path)
    ax = train_data.plot(rot=0, color=colors[:len(train_data.columns)])
    test_data.plot(ax=ax, rot=0, color='orange')
    plt.xticks(fontsize=17, fontweight='bold', fontname='Times New Roman')
    plt.yticks(fontsize=17, fontweight='bold', fontname='Times New Roman')
    # ax.set_ylabel(train_ylabel, fontsize=16, fontweight='bold', fontname='Times New Roman')
    ax.set_ylabel(f'{train_ylabel} ', fontsize=16, fontweight='bold', fontname='Times New Roman')
    ax.set_xlabel('Epochs', fontsize=16,fontweight='bold', fontname='Times New Roman')
    font = FontProperties(family='Times New Roman', size=16, weight='bold')
    plt.legend(['Training Accuracy', 'Testing Accuracy'], prop=font)
    plt.savefig(output_filename)
plot_and_save('features/train_accuracy.pkl', 'features/test_accuracy.pkl', 'Accuracy', 'Accuracy', 'Graph/accuracy_curve.jpg', colors)
plt.show()


'===== LOSS ====='

# colors = ['#2D2DE3', '#1B5428']      
colors = ['#85079E', '#D57100']
def plot_and_save(train_file_path, test_file_path, train_ylabel, test_ylabel, output_filename, colors):
    train_data = pd.read_pickle(train_file_path)
    test_data = pd.read_pickle(test_file_path)
    ax = train_data.plot(rot=0, color=colors[:len(train_data.columns)])
    test_data.plot(ax=ax, rot=0, color='orange')
    plt.xticks(fontsize=17, fontweight='bold', fontname='Times New Roman')
    plt.yticks(fontsize=17, fontweight='bold', fontname='Times New Roman')
    ax.set_ylabel(train_ylabel, fontsize=16, fontweight='bold', fontname='Times New Roman')
    ax.set_xlabel('Epochs', fontsize=16, fontweight='bold', fontname='Times New Roman')
    font = FontProperties(family='Times New Roman', size=16, weight='bold')
    plt.legend(['Training Loss', 'Testing Loss'], prop=font)
    plt.savefig(output_filename)
plot_and_save('features/train_loss.pkl', 'features/test_loss.pkl', 'Loss', 'Loss', 'Graph/Loss_curve.jpg', colors)
plt.show()

      
  

