program multilabel_scoring_example
 use sklearn,only:dp,multi_output_classifier,multioutput_probability,gaussian_nb,named_scorer,get_scorer, &
   roc_auc_score,average_precision_score
 implicit none
 type(multi_output_classifier)::model
 type(gaussian_nb)::base
 type(named_scorer)::scorer
 type(multioutput_probability),allocatable::probability(:)
 integer::y(12,3),i,j
 real(dp)::x(12,2),response(12,3)
 do i=1,12
  x(i,:)=[real(i,dp)/10,sin(real(i,dp))]
  y(i,:)=[mod(i,2),mod(i/2,2),mod(i/3,2)]
 end do
 call model%fit(x,y,base)
 scorer=get_scorer('f1_samples')
 print *,'Sample-wise F1:',scorer%score(model,x,y)
 probability=model%predict_proba(x)
 do j=1,3
  response(:,j)=probability(j)%values(:,size(probability(j)%values,2))
 end do
 print *,'Macro ROC AUC:',roc_auc_score(y,response)
 print *,'Micro average precision:',average_precision_score(y,response,average='micro')
 scorer=get_scorer('roc_auc')
 print *,'Named macro ROC AUC:',scorer%score(model,x,y)
 scorer=get_scorer('average_precision')
 print *,'Named macro average precision:',scorer%score(model,x,y)
end program
