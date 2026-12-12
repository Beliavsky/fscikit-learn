program reference_gp_composition_driver
 use sklearn_common,only:dp,require
 use sklearn_gp_classification,only:gaussian_process_classifier
 use sklearn_base_dispatch,only:train_classifier,labels,probabilities,decisions,base_classes
 use sklearn_sparse_leaf_dispatch,only:sparse_train_classifier,sparse_labels
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_decomposition,only:pca
 use sklearn_frozen,only:frozen_estimator
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_voting,only:voting_classifier,voting_estimator
 use sklearn_bagging,only:bagging_classifier
 use sklearn_naive_bayes,only:gaussian_nb
 use sklearn_recursive_selection,only:rfe
 use sklearn_sequential_selection,only:sequential_feature_selector
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 class(*),allocatable,target::base
 type(pipeline)::pipe
 type(standard_scaler)::scale
 type(pca)::components
 type(frozen_estimator)::frozen
 type(voting_classifier)::vote
 type(voting_estimator)::voters(2)
 type(bagging_classifier)::bag
 type(gaussian_nb)::nb
 type(sequential_feature_selector)::sequence
 type(rfe)::recursive
 type(select_from_model)::selector
 type(csr_matrix)::sx,sq
 type(composition_matrix)::query
 real(dp),allocatable::x(:,:),q(:,:),w(:),p(:,:),d(:,:),lp(:,:),prediction(:),importance(:)
 integer,allocatable::y(:),classes(:),mask(:),ranking(:)
 integer::u,v,total,id,n,f,m,k,family,mode,weighted,storage,i
 character(512)::input,output
 call get_command_argument(1,input);call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');open(newunit=v,file=trim(output),status='replace')
 read(u,*)total
 do id=1,total
  read(u,*)n,f,m,k,family,mode,weighted,storage
  allocate(x(n,f),q(m,f),w(n),y(n),mask(f),ranking(f),importance(f))
  read(u,*)x;read(u,*)y;read(u,*)w;read(u,*)q
  mask=1;ranking=1;importance=0;sx=csr_from_dense(x);sq=csr_from_dense(q)
  call make_base()
  select case(mode)
  case(0)
   if(storage==1)then
    if(weighted==1)then
     call sparse_train_classifier(base,sx,y,w)
    else
     call sparse_train_classifier(base,sx,y)
    endif
   else
    if(weighted==1)then
     call train_classifier(base,x,y,w)
    else
     call train_classifier(base,x,y)
    endif
   endif
   call leaf_response(base,q)
  case(1,2)
   pipe=pipeline();scale=standard_scaler();scale%with_mean=storage==0
   allocate(pipe%steps(2));pipe%steps(1)%name='transform';pipe%steps(2)%name='clf'
   if(mode==1)then
    allocate(pipe%steps(1)%model,source=scale)
   else
    components=pca();components%svd_solver='covariance_eigh';components%n_components=2
    allocate(pipe%steps(1)%model,source=components)
   endif
   allocate(pipe%steps(2)%model,source=base)
   if(storage==0)then
    if(weighted==1)then
     call pipe%fit(x,y,w)
    else
     call pipe%fit(x,y)
    endif
    prediction=real(pipe%predict_class(q),dp);p=pipe%predict_proba(q);allocate(d(m,0),lp(m,0))
   else
    if(weighted==1)then
     call pipe%fit(sx,y,w)
    else
     call pipe%fit(sx,y)
    endif
    prediction=real(pipe%predict_class(sq),dp);p=pipe%predict_proba(sq);allocate(d(m,0),lp(m,0))
   endif
   classes=pipe%classes_
  case(3)
   call train_classifier(base,x,y);frozen%estimator=>base;call frozen%fit()
   if(allocated(query%dense))deallocate(query%dense)
   if(allocated(query%sparse))deallocate(query%sparse)
   if(storage==0)then
    query%dense=q
   else
    query%sparse=sq
   endif
   p=frozen%bridge_component_proba(query);allocate(d(m,0),lp(m,0))
   if(storage==0)then
    prediction=real(frozen%predict_class(q),dp)
   else
    prediction=real(sparse_labels(base,sq),dp)
   endif
   classes=frozen%get_classes()
  case(4)
   call require(storage==0,'voting discriminant base requires dense input')
   vote=voting_classifier();vote%voting='soft';vote%weights=[2._dp,1._dp]
   if(allocated(voters(1)%estimator))deallocate(voters(1)%estimator,voters(2)%estimator)
   voters(1)%name='disc';voters(2)%name='nb';allocate(voters(1)%estimator,source=base);allocate(voters(2)%estimator,source=nb)
   if(weighted==1)then
    call vote%fit(x,y,voters,w)
   else
    call vote%fit(x,y,voters)
   endif
   prediction=real(vote%predict(q),dp);p=vote%predict_proba(q);classes=vote%classes_;allocate(d(m,0),lp(m,0))
  case(5)
   bag=bagging_classifier();bag%n_estimators=5;bag%max_samples_fraction=.8_dp;bag%max_features_fraction=.75_dp;bag%random_state=17
   if(storage==0)then
    if(weighted==1)then
     call bag%fit(x,y,base,w)
    else
     call bag%fit(x,y,base)
    endif
    prediction=real(bag%predict(q),dp);p=bag%predict_proba(q);lp=bag%predict_log_proba(q);allocate(d(m,0))
   else
    if(weighted==1)then
     call bag%fit(sx,y,base,w)
    else
     call bag%fit(sx,y,base)
    endif
    prediction=real(bag%predict(sq),dp);p=bag%predict_proba(sq);lp=bag%predict_log_proba(sq);allocate(d(m,0))
   endif
   classes=bag%classes_
  case(6,8)
   recursive=rfe();recursive%n_features_to_select=2;if(mode==8)recursive%n_features_to_select=f
   if(storage==0)then
    if(weighted==1)then
     call recursive%fit(x,y,base,sample_weight=w)
    else
     call recursive%fit(x,y,base)
    endif
    prediction=real(recursive%predict_classes(q),dp);p=recursive%predict_proba(q);allocate(d(m,0),lp(m,0))
   else
    if(weighted==1)then
     call recursive%fit(sx,y,base,sample_weight=w)
    else
     call recursive%fit(sx,y,base)
    endif
    prediction=real(recursive%predict_classes(sq),dp);p=recursive%predict_proba(sq);allocate(d(m,0),lp(m,0))
   endif
   classes=base_classes(recursive%estimator_);mask=merge(1,0,recursive%support_);ranking=recursive%ranking_
  case(7)
   selector=select_from_model();selector%threshold='mean';allocate(selector%estimator,source=base)
   if(storage==0)then
    if(weighted==1)then
     call selector%fit(x,y,sample_weight=w)
    else
     call selector%fit(x,y)
    endif
   else
    if(weighted==1)then
     call selector%fit(sx,y,sample_weight=w)
    else
     call selector%fit(sx,y)
    endif
   endif
   mask=merge(1,0,selector%get_support());importance=selector%feature_importances();call leaf_response(selector%estimator_,q)
  case(9)
   sequence=sequential_feature_selector();sequence%n_features_to_select=2;sequence%cv=3
   if(storage==0)then
    if(weighted==1)then
     call sequence%fit(x,y,base,sample_weight=w)
    else
     call sequence%fit(x,y,base)
    endif
   else
    if(weighted==1)then
     call sequence%fit(sx,y,base,sample_weight=w)
    else
     call sequence%fit(sx,y,base)
    endif
   endif
   mask=merge(1,0,sequence%get_support())
   call train_classifier(base,x(:,pack([(i,i=1,f)],mask==1)),y)
   call leaf_response(base,q(:,pack([(i,i=1,f)],mask==1)))
  end select
  write(v,*)id,size(classes),size(d,2),size(lp,2)
  write(v,*)classes;write(v,*)prediction;write(v,*)p;write(v,*)d;write(v,*)lp
  write(v,*)mask;write(v,*)ranking;write(v,*)importance
  deallocate(base,x,q,w,y,mask,ranking,importance,classes,p,d,lp,prediction)
 enddo
 close(u);close(v)
contains
 subroutine make_base()
  allocate(gaussian_process_classifier::base)
  select type(base)
  type is(gaussian_process_classifier)
   if(family==31)then
    base%amplitude=1.4_dp;base%length_scale=.7_dp;base%warm_start=.true.;base%max_iter_predict=35
   endif
   if(family==32)base%multi_class='one_vs_one'
  end select
 end subroutine
 subroutine leaf_response(model,query_x)
  class(*),intent(in)::model
  real(dp),intent(in)::query_x(:,:)
  prediction=real(labels(model,query_x),dp);p=probabilities(model,query_x);classes=base_classes(model)
  allocate(d(size(query_x,1),0),lp(size(query_x,1),0))
 end subroutine
end program
