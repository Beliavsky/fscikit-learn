program reference_recursive_composition_driver
  use sklearn_common,only:dp
  use sklearn_recursive_selection,only:rfe,rfecv
  use sklearn_pipeline,only:pipeline
  use sklearn_linear_model,only:ridge,logistic_regression,poisson_regressor
  use sklearn_preprocessing,only:standard_scaler
  use sklearn_search,only:grid_search_cv
  use sklearn_parameter_space,only:param
  use sklearn_feature_extraction,only:feature_string
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(rfe)::single
  type(rfecv)::cross
  class(rfe),allocatable::selector,observed
  class(*),allocatable::base,tail
  type(ridge)::reg,tail_reg
  type(logistic_regression)::lr
  type(poisson_regressor)::glm
  type(standard_scaler)::scaler
  type(pipeline)::pipe,inner,view
  type(grid_search_cv)::search
  type(csr_matrix)::a,q
  type(composition_matrix)::mapped,back
  type(feature_string),allocatable::names(:),fit_names(:)
  real(dp),allocatable::x(:,:),z(:,:),y(:),truth(:),w(:),qw(:),prediction(:),prob(:,:),decision(:,:),logs(:,:)
  integer,allocatable::labels(:)
  integer::n,p,m,kind,use_cv,role,storage,scaled,weighted,named,u,o,i,j,k,count,layout
  real(dp)::score,weighted_score
  character(1024)::input,output
  character(80)::axis1,axis2
  character(80),allocatable::text_names(:)
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=u,file=trim(input),status='old')
  read(u,*)n,p,m,kind,use_cv,role,storage,scaled,weighted,named
  allocate(x(n,p),z(m,p),y(n),truth(m),w(n),qw(m),names(p))
  read(u,*)y;read(u,*)truth;read(u,*)w;read(u,*)qw
  do i=1,n;read(u,*)x(i,:);enddo
  do i=1,m;read(u,*)z(i,:);enddo
  do i=1,p;names(i)%text='feature_'//digit(i-1);enddo
  close(u)
  if(named==1)then
    fit_names=names;allocate(text_names(p))
    do i=1,p;text_names(i)=names(i)%text;enddo
  endif
  reg%alpha=.1_dp;reg%solver='lsqr';reg%tol=1.e-10_dp;reg%max_iter=1000
  tail_reg=reg;tail_reg%alpha=.3_dp
  lr%c=.8_dp;lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500
  glm%alpha=.1_dp;glm%tol=1.e-10_dp;glm%max_iter=100
  select case(kind)
  case(0);allocate(base,source=reg);allocate(tail,source=tail_reg)
  case(1);allocate(base,source=lr);allocate(tail,source=lr)
  case(2);allocate(base,source=glm);allocate(tail,source=glm)
  end select
  single%n_features_to_select=2;single%step=2;cross%min_features_to_select=1;cross%step=2;cross%cv=3
  if(use_cv==1)then
    allocate(selector,source=cross)
  else
    allocate(selector,source=single)
  endif
  allocate(selector%estimator,source=base)
  scaler%with_mean=.false.;a=csr_from_dense(x);q=csr_from_dense(z)
  layout=role;if(role==5)layout=0
  if(role==6)layout=1
  if(layout/=3.and.role/=4)then
    count=1+scaled;allocate(inner%steps(count));j=1
    if(scaled==1)then
      inner%steps(j)%name='scale';allocate(inner%steps(j)%model,source=scaler);j=j+1
    endif
    inner%steps(j)%name='select';allocate(inner%steps(j)%model,source=selector)
    if(layout==1)then
      pipe=inner
    else if(layout==2)then
      allocate(pipe%steps(2));pipe%steps(1)%name='prefix';allocate(pipe%steps(1)%model,source=inner)
      pipe%steps(2)%name='tail';allocate(pipe%steps(2)%model,source=tail)
    else
      allocate(pipe%steps(count+1));pipe%steps(:count)=inner%steps
      pipe%steps(count+1)%name='tail';allocate(pipe%steps(count+1)%model,source=tail)
    endif
  endif
  if(role>=4)then
    if(role==4)then
      allocate(search%estimator,source=selector)
    else
      allocate(search%estimator,source=pipe)
    endif
    axis1='n_features_to_select';if(use_cv==1)axis1='min_features_to_select'
    axis2='estimator__alpha';if(kind==1)axis2='estimator__C'
    if(role/=4)then
      axis1='select__'//trim(axis1);axis2='select__'//trim(axis2)
    endif
    allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
    search%param_grid(1)%axes(1)%name=trim(axis1);search%param_grid(1)%axes(1)%values=[param(1),param(2)]
    search%param_grid(1)%axes(2)%name=trim(axis2);search%param_grid(1)%axes(2)%values=[param(.1_dp),param(.5_dp)]
    search%cv=3;search%scoring='auto'
    call search%fit(x,y)
    if(role==4)then
      select type(best=>search%best_estimator_)
      class is(rfe);allocate(observed,source=best)
      end select
    else
      select type(best=>search%best_estimator_)
      type is(pipeline);pipe=best
      end select
    endif
  else if(role==3)then
    if(storage==0)then
      call selector%fit(x,y,feature_names=text_names)
    else
      call selector%fit(a,y,feature_names=text_names)
    endif
    allocate(observed,source=selector)
  else
    if(storage==0)then
      if(weighted==1)then
        call pipe%fit(x,y,w,feature_names=fit_names)
      else
        call pipe%fit(x,y,feature_names=fit_names)
      endif
    else
      if(weighted==1)then
        call pipe%fit(a,y,w,feature_names=fit_names)
      else
        call pipe%fit(a,y,feature_names=fit_names)
      endif
    endif
  endif
  if(role/=3.and.role/=4)then
    if(layout==1)then
      view=pipe
    else if(layout==2)then
      select type(child=>pipe%steps(1)%model)
      type is(pipeline);view=child
      end select
    else
      view=pipe%slice(1,size(pipe%steps)-1)
    endif
    select type(child=>view%steps(size(view%steps))%model)
    class is(rfe);allocate(observed,source=child)
    end select
    mapped=view%transform_mixed(z)
    back=view%inverse_transform_mixed(mapped%to_dense())
    names=view%get_feature_names_out()
  else
    mapped%dense=observed%transform(z);back%dense=observed%inverse_transform(mapped%dense)
    names=observed%get_feature_names_out()
  endif
  if(kind==1)then
    if(role==3.or.role==4)then
      labels=observed%predict_classes(z);prob=observed%predict_proba(z);decision=observed%decision_function(z)
      score=observed%score(z,truth);weighted_score=observed%score(z,truth,qw)
    else
      labels=pipe%predict_class(z);prob=pipe%predict_proba(z);decision=pipe%decision_function(z);logs=pipe%predict_log_proba(z)
      score=pipe%score(z,truth);weighted_score=pipe%score(z,truth,qw)
    endif
  else
    if(role==3.or.role==4)then
      prediction=observed%predict(z);score=observed%score(z,truth);weighted_score=observed%score(z,truth,qw)
    else
      prediction=pipe%predict(z);score=pipe%score(z,truth);weighted_score=pipe%score(z,truth,qw)
    endif
  endif
  open(newunit=o,file=trim(output),status='replace')
  write(o,*)observed%n_features_in_,observed%n_features_;write(o,*)merge(1,0,observed%support_);write(o,*)observed%ranking_
  write(o,*)size(names);do i=1,size(names);write(o,'(a)')names(i)%text;enddo
  call matrix(mapped%to_dense());call matrix(back%to_dense())
  if(kind==1)then
    write(o,*)labels;call matrix(prob);call matrix(decision)
    if(role/=3.and.role/=4)call matrix(logs)
  else
    write(o,'(*(es25.16e3,1x))')prediction
  endif
  write(o,'(es25.16e3)')score;write(o,'(es25.16e3)')weighted_score
  select type(observed)
  type is(rfecv)
    write(o,*)size(observed%cv_results_%n_features);write(o,*)observed%cv_results_%n_features
    write(o,'(*(es25.16e3,1x))')observed%cv_results_%mean_test_score
    write(o,'(*(es25.16e3,1x))')observed%cv_results_%std_test_score;call matrix(observed%cv_results_%split_test_score)
  end select
  if(role>=4)then
    write(o,*)search%best_index_;write(o,'(es25.16e3)')search%best_score_
    write(o,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score(:,1)
    write(o,*)search%cv_results_%rank_test_score(:,1)
  endif
  close(o)
contains
  function digit(i)result(text)
    integer,intent(in)::i
    character(:),allocatable::text
    character(32)::buffer
    write(buffer,'(i0)')i;text=trim(buffer)
  end function
  subroutine matrix(v)
    real(dp),intent(in)::v(:,:)
    integer::i
    do i=1,size(v,1);write(o,'(*(es25.16e3,1x))')v(i,:);enddo
  end subroutine
end program
