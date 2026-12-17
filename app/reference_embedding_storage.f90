program reference_embedding_storage
  use sklearn_tree_embedding
  use sklearn_sparse, only: csr_matrix
  use sklearn_csc,only:csc_matrix
  use sklearn_common, only: dp
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(random_trees_embedding) :: model
  type(legacy_random_state)::primary,secondary
  integer(int64)::stream_seed
  real(dp)::discard,tail(3)
  integer::cache,selected,tree
  character(24)::tree_key
  type(csr_matrix) :: csr_train,csr_query,csr_path,train_sparse,query_sparse
  type(csc_matrix)::train_csc,query_csc
  integer::storage,query_storage
  character(32) :: mode
  real(dp) :: leaf_fraction,split_fraction
  integer :: leaf_kind,split_kind
  real(dp), allocatable :: x(:,:),query(:,:),weight(:),encoded(:,:),prediction(:,:),categories(:)
  integer, allocatable :: leaves(:,:),query_leaves(:,:),indicator(:,:),pointer(:),samples(:,:),stats(:,:),offsets(:)
  character(64), allocatable :: names(:)
  character(1024) :: input,output
  character(32) :: prefix,key
  integer :: u,v,stages,stage,n,p,m,warm,weighted,method,i,j,k
  call get_command_argument(1,input); call get_command_argument(2,output)
  call get_command_argument(3,mode)
  open(newunit=u,file=trim(input),status='old',action='read')
  open(newunit=v,file=trim(output),status='replace',action='write'); read(u,*) stages,stream_seed,cache
  call seed_legacy_uint32(primary,stream_seed);call secondary%seed(123)
  if(cache==1)discard=primary%normal()
  do stage=1,stages
    read(u,*) n,p,m,model%n_estimators,model%max_depth,model%min_samples_leaf,model%min_samples_split, &
      model%random_state,warm,weighted,method,model%min_impurity_decrease,selected,storage,query_storage
    if(mode=='extended') then
      read(u,*) model%max_leaf_nodes,model%min_weight_fraction_leaf,leaf_kind,leaf_fraction,split_kind,split_fraction
      if(leaf_kind==1) call model%set_min_samples_leaf(leaf_fraction)
      if(split_kind==1) call model%set_min_samples_split(split_fraction)
    end if
    model%warm_start=warm==1
    if(allocated(x)) deallocate(x,query)
    if(allocated(weight)) deallocate(weight)
    call read_matrix(storage,n,p,x,train_sparse,train_csc)
    if(weighted==1) then
      allocate(weight(n)); read(u,*) weight
    end if
    call read_matrix(query_storage,m,p,query,query_sparse,query_csc)
    if(method==3) then
      model%one_hot_encoder_%drop='first'; model%one_hot_encoder_%handle_unknown='ignore'
      model%one_hot_encoder_%max_categories=2
    end if
    if(storage==0)then
      if(selected==0)then
        if(method==2)then
          csr_train=model%fit_transform_csr(x,weight);encoded=csr_train%to_dense()
        else if(method==0)then
          encoded=model%fit_transform(x,weight)
        else
          call model%fit(x,weight);encoded=model%transform(x)
        end if
      else if(selected==1)then
        if(method==2)then
          csr_train=model%fit_transform_csr(x,weight,random_state=primary);encoded=csr_train%to_dense()
        else if(method==0)then
          encoded=model%fit_transform(x,weight,random_state=primary)
        else
          call model%fit(x,weight,random_state=primary);encoded=model%transform(x)
        end if
      else if(selected==2)then
        if(method==2)then
          csr_train=model%fit_transform_csr(x,weight,random_state=secondary);encoded=csr_train%to_dense()
        else if(method==0)then
          encoded=model%fit_transform(x,weight,random_state=secondary)
        else
          call model%fit(x,weight,random_state=secondary);encoded=model%transform(x)
        end if
      end if
      if(method/=2)csr_train=model%transform_csr(x)
      leaves=model%apply(x)
    else if(storage==1)then
      if(selected==0)then
        if(method==2)then
          csr_train=model%fit_transform_csr(train_sparse,weight);encoded=csr_train%to_dense()
        else if(method==0)then
          encoded=model%fit_transform(train_sparse,weight)
        else
          call model%fit(train_sparse,weight);encoded=model%transform(train_sparse)
        end if
      else if(selected==1)then
        if(method==2)then
          csr_train=model%fit_transform_csr(train_sparse,weight,random_state=primary);encoded=csr_train%to_dense()
        else if(method==0)then
          encoded=model%fit_transform(train_sparse,weight,random_state=primary)
        else
          call model%fit(train_sparse,weight,random_state=primary);encoded=model%transform(train_sparse)
        end if
      else if(selected==2)then
        if(method==2)then
          csr_train=model%fit_transform_csr(train_sparse,weight,random_state=secondary);encoded=csr_train%to_dense()
        else if(method==0)then
          encoded=model%fit_transform(train_sparse,weight,random_state=secondary)
        else
          call model%fit(train_sparse,weight,random_state=secondary);encoded=model%transform(train_sparse)
        end if
      end if
      if(method/=2)csr_train=model%transform_csr(train_sparse)
      leaves=model%apply(train_sparse)
    else if(storage==2)then
      if(selected==0)then
        if(method==2)then
          csr_train=model%fit_transform_csr(train_csc,weight);encoded=csr_train%to_dense()
        else if(method==0)then
          encoded=model%fit_transform(train_csc,weight)
        else
          call model%fit(train_csc,weight);encoded=model%transform(train_csc)
        end if
      else if(selected==1)then
        if(method==2)then
          csr_train=model%fit_transform_csr(train_csc,weight,random_state=primary);encoded=csr_train%to_dense()
        else if(method==0)then
          encoded=model%fit_transform(train_csc,weight,random_state=primary)
        else
          call model%fit(train_csc,weight,random_state=primary);encoded=model%transform(train_csc)
        end if
      else if(selected==2)then
        if(method==2)then
          csr_train=model%fit_transform_csr(train_csc,weight,random_state=secondary);encoded=csr_train%to_dense()
        else if(method==0)then
          encoded=model%fit_transform(train_csc,weight,random_state=secondary)
        else
          call model%fit(train_csc,weight,random_state=secondary);encoded=model%transform(train_csc)
        end if
      end if
      if(method/=2)csr_train=model%transform_csr(train_csc)
      leaves=model%apply(train_csc)
    end if
    if(query_storage==0)then
      csr_query=model%transform_csr(query);csr_path=model%decision_path_csr(query)
      prediction=model%transform(query);query_leaves=model%apply(query)
      indicator=model%decision_path(query,pointer)
    else if(query_storage==1)then
      csr_query=model%transform_csr(query_sparse);csr_path=model%decision_path_csr(query_sparse)
      prediction=model%transform(query_sparse);query_leaves=model%apply(query_sparse)
      indicator=model%decision_path(query_sparse,pointer)
    else if(query_storage==2)then
      csr_query=model%transform_csr(query_csc);csr_path=model%decision_path_csr(query_csc)
      prediction=model%transform(query_csc);query_leaves=model%apply(query_csc)
      indicator=model%decision_path(query_csc,pointer)
    end if
    samples=model%estimators_samples();names=model%get_feature_names_out()
    write(prefix,'(a,i0,a)') 's',stage,'_'
    call emit_csr('csr_train',csr_train); call emit_csr('csr_query',csr_query); call emit_csr('csr_path',csr_path)
    if(storage==1)call emit_csr('input',train_sparse)
    if(storage==2)call emit_csc('input',train_csc)
    if(query_storage==1)call emit_csr('input_query',query_sparse)
    if(query_storage==2)call emit_csc('input_query',query_csc)

    call emit('train',reshape(encoded,[size(encoded)])); call emit('query',reshape(prediction,[size(prediction)]))
    call emit('leaves',real(reshape(leaves,[size(leaves)]),dp))
    call emit('query_leaves',real(reshape(query_leaves,[size(query_leaves)]),dp))
    call emit('path',real(reshape(indicator,[size(indicator)]),dp)); call emit('pointer',real(pointer,dp))
    call emit('samples',real(reshape(samples,[size(samples)]),dp)); call emit('seeds',real(model%estimator_seeds_,dp))
    call emit('random_target',model%random_target_); call emit('importances',model%feature_importances_)
    call emit('counts',real([model%n_features_in_,model%n_features_out_,model%n_estimators_,model%n_samples_fit_, &
      model%n_added_,model%n_outputs_],dp))
    if(allocated(stats)) deallocate(stats,offsets)
    allocate(stats(model%n_estimators_,4),offsets(model%n_estimators_+1)); offsets(1)=0
    categories=[real(dp)::]
    do i=1,model%n_estimators_
      stats(i,:)=[model%estimators_(i)%node_count_,model%estimators_(i)%get_depth(), &
        model%estimators_(i)%get_n_leaves(),model%estimators_(i)%max_features_]
      categories=[categories,model%one_hot_encoder_%categories_(i)%values]
      offsets(i+1)=size(categories)
    end do
    call emit('tree_stats',real(reshape(stats,[size(stats)]),dp)); call emit('categories',categories)
    call emit('category_offsets',real(offsets,dp))
    key=trim(prefix)//'names'; write(v,'(a,*(1x,a))') trim(key),(trim(names(i)),i=1,size(names))
    do tree=1,model%n_estimators_
      write(tree_key,'(a,i0,a)')'tree',tree,'_'
      call emit(trim(tree_key)//'feature',real(model%estimators_(tree)%nodes_(:model%estimators_(tree)%node_count_)%feature,dp))
      call emit(trim(tree_key)//'left',real(model%estimators_(tree)%nodes_(:model%estimators_(tree)%node_count_)%left,dp))
      call emit(trim(tree_key)//'right',real(model%estimators_(tree)%nodes_(:model%estimators_(tree)%node_count_)%right,dp))
      call emit(trim(tree_key)//'missing',real(merge(1,0,model%estimators_(tree)%nodes_(:model%estimators_(tree)%node_count_)%missing_go_left),dp))
      call emit(trim(tree_key)//'threshold',model%estimators_(tree)%nodes_(:model%estimators_(tree)%node_count_)%threshold)
      call emit(trim(tree_key)//'value',model%estimators_(tree)%nodes_(:model%estimators_(tree)%node_count_)%value)
      call emit(trim(tree_key)//'mass',model%estimators_(tree)%nodes_(:model%estimators_(tree)%node_count_)%weighted_n_samples)
      call emit(trim(tree_key)//'impurity',model%estimators_(tree)%nodes_(:model%estimators_(tree)%node_count_)%impurity)
    end do
    do j=1,3
      tail=[primary%normal(),primary%uniform(),real(primary%raw_uint32(),dp)]
      write(tree_key,'(a,i0)')'tail',j;call emit(trim(tree_key),tail)
      tail=[secondary%normal(),secondary%uniform(),real(secondary%raw_uint32(),dp)]
      write(tree_key,'(a,i0)')'other',j;call emit(trim(tree_key),tail)
    end do

  end do
  close(u); close(v)
contains
  subroutine read_matrix(form,n,p,dense,csr,csc)
    integer,intent(in)::form,n,p
    real(dp),allocatable,intent(out)::dense(:,:)
    type(csr_matrix),intent(out)::csr
    type(csc_matrix),intent(out)::csc
    integer::count,row
    if(form==0)then
      allocate(dense(n,p))
      do row=1,n
        read(u,*)dense(row,:)
      end do
    else
      allocate(dense(0,p));read(u,*)count
      if(form==1)then
        csr%n_rows=n;csr%n_cols=p
        allocate(csr%indptr(n+1),csr%indices(count),csr%data(count))
        read(u,*)csr%indptr;read(u,*)csr%indices;read(u,*)csr%data
      else
        csc%n_rows=n;csc%n_cols=p
        allocate(csc%indptr(p+1),csc%indices(count),csc%data(count))
        read(u,*)csc%indptr;read(u,*)csc%indices;read(u,*)csc%data
      end if
    end if
  end subroutine
  subroutine emit_csc(name,matrix)
    character(*),intent(in)::name
    type(csc_matrix),intent(in)::matrix
    call emit(name//'_shape',real([matrix%n_rows,matrix%n_cols],dp))
    call emit(name//'_indptr',real(matrix%indptr,dp))
    call emit(name//'_indices',real(matrix%indices,dp));call emit(name//'_data',matrix%data)
  end subroutine
  subroutine emit_csr(name,matrix)
    character(*), intent(in) :: name
    type(csr_matrix), intent(in) :: matrix
    call emit(name//'_shape',real([matrix%n_rows,matrix%n_cols],dp))
    call emit(name//'_indptr',real(matrix%indptr,dp))
    call emit(name//'_indices',real(matrix%indices,dp)); call emit(name//'_data',matrix%data)
  end subroutine
  subroutine emit(name,values)
    character(*), intent(in) :: name
    real(dp), intent(in) :: values(:)
    write(v,'(a,*(1x,es27.17e3))') trim(prefix)//name,values
  end subroutine
end program
